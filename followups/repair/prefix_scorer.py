"""Coherent finite-menu scoring for the original set of terminated paths."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrefixPlan:
    leaves: dict
    children: dict
    frontiers: tuple
    representative: dict


def make_plan(menu):
    if set(menu) != {'A', 'B'} or any(not menu[label] for label in 'AB'):
        raise ValueError('Finite menu must contain both answer labels')
    leaves, children = {}, {}
    for label in 'AB':
        for item in menu[label]:
            path = tuple(item)
            if not path or any(type(token) is not int or token < 0 for token in path):
                raise ValueError('Invalid token path')
            if path in leaves:
                raise ValueError('Duplicate terminal token path')
            leaves[path] = label
            for position, token in enumerate(path):
                children.setdefault(path[:position], set()).add(token)
    if set(leaves) & set(children):
        raise ValueError('Terminal token path is a prefix of another path')
    children = {prefix: tuple(sorted(tokens)) for prefix, tokens in children.items()}
    frontiers = tuple(sorted(prefix for prefix, tokens in children.items()
                             if all(prefix+(t,) not in children for t in tokens)))
    representative = {}
    for frontier in frontiers:
        for depth in range(1, len(frontier)+1):
            representative.setdefault(frontier[:depth], frontier)
    if set(representative) != set(children) - {()}:
        raise RuntimeError('Every nonroot prefix needs a representative causal forward position')
    return PrefixPlan(leaves, children, frontiers, representative)


def logsumexp(values):
    values = tuple(values)
    top = max(values)
    return top + math.log(math.fsum(math.exp(x-top) for x in values))


def combine(plan, log_edges):
    """Assign one normalized conditional distribution to each unique history."""
    if set(log_edges) != set(plan.children):
        raise ValueError('Missing or extra finite-menu histories')
    for prefix, tokens in plan.children.items():
        edges = log_edges[prefix]
        if set(edges) != set(tokens) or any(not math.isfinite(value) or value > 0 for value in edges.values()):
            raise ValueError('Invalid conditional edges')
        if logsumexp(edges.values()) > 2e-12:
            raise ArithmeticError('Conditional branches exceed unit mass')
    reach = {(): 0.0}
    for prefix in sorted(plan.children, key=len):
        for token, log_prob in log_edges[prefix].items():
            reach[prefix+(token,)] = reach[prefix] + log_prob
    logs = {label: logsumexp(reach[path] for path, assigned in plan.leaves.items() if assigned == label)
            for label in 'AB'}
    joint = logsumexp(logs.values())
    root_max = math.exp(logsumexp(log_edges[()].values()))
    mass = math.exp(joint)
    # Recompute by multiplying the edge probabilities along each path independently.
    leaf_sum = math.fsum(math.prod(math.exp(log_edges[path[:i]][token])
                                  for i, token in enumerate(path)) for path in plan.leaves)
    if (mass > 1.0 or mass > root_max + 2e-12
            or not math.isclose(mass, leaf_sum, rel_tol=2e-12, abs_tol=2e-15)):
        raise ArithmeticError('Finite union violates probability bounds or independent path arithmetic')
    return {'path_p_first': math.exp(logs['A']-joint), 'path_answer_mass': mass,
            'path_log_mass_A': logs['A'], 'path_log_mass_B': logs['B'],
            'root_menu_upper_bound': root_max, 'prefix_count': len(plan.children)}


def edge_distributions(model, pad_id, sequences, requests, device):
    """Read requested causal positions, then normalize over the complete vocabulary."""
    import torch

    width = max(map(len, sequences))
    input_ids = torch.tensor([[pad_id]*(width-len(ids))+list(ids) for ids in sequences],
                             device=device, dtype=torch.long)
    mask = torch.tensor([[0]*(width-len(ids))+[1]*len(ids) for ids in sequences],
                         device=device, dtype=torch.long)
    keep = max(offset for _, offset, _ in requests)+1
    positions = (mask.cumsum(-1)-1).clamp_min(0)
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=keep).logits
        rows, offsets, token_sets = zip(*requests)
        rs = torch.tensor(rows, device=device)
        js = torch.tensor([keep-1-offset for offset in offsets], device=device)
        source = logits[rs, js].double()
        if not torch.isfinite(source).all():
            raise ArithmeticError('Nonfinite model logits')
        denominators = source.logsumexp(dim=-1)
        query_rows = torch.tensor([j for j, tokens in enumerate(token_sets) for _ in tokens], device=device)
        query_tokens = torch.tensor([tok for tokens in token_sets for tok in tokens], device=device)
        answers = (source[query_rows, query_tokens]-denominators[query_rows]).tolist()
    output, start = [], 0
    for tokens in token_sets:
        output.append(dict(zip(tokens, answers[start:start+len(tokens)])))
        start += len(tokens)
    return output


def batch_scores(model, pad_id, inputs, device='cuda', frontier_batch=48):
    plans = [make_plan(menu) for _, menu in inputs]
    root = edge_distributions(model, pad_id, [ids for ids, _ in inputs],
                              [(i, 0, p.children[()]) for i, p in enumerate(plans)], device)
    actual = [{(): node} for node in root]
    frontiers = [(i, frontier, tuple(p for p, f in plan.representative.items() if f == frontier))
                 for i, plan in enumerate(plans) for frontier in plan.frontiers if frontier]
    for start in range(0, len(frontiers), frontier_batch):
        group = frontiers[start:start+frontier_batch]
        sequences = [list(inputs[i][0])+list(frontier) for i, frontier, _ in group]
        metadata = [(row, i, len(frontier)-len(prefix), prefix)
                    for row, (i, frontier, prefixes) in enumerate(group) for prefix in prefixes]
        requests = [(row, offset, plans[i].children[prefix]) for row, i, offset, prefix in metadata]
        verified = edge_distributions(model, pad_id, sequences, requests, device)
        for (_, i, _, prefix), distribution in zip(metadata, verified):
            actual[i][prefix] = distribution
    return [combine(plan, edges) for plan, edges in zip(plans, actual)]


def single_history_reference(model, pad_id, ids, menu, device='cuda'):
    """Unbatched replay using only each prefix's own sequence, with no suffix reuse."""
    plan = make_plan(menu)
    distributions = {prefix: edge_distributions(model, pad_id, [list(ids)+list(prefix)],
                     [(0, 0, tokens)], device)[0] for prefix, tokens in plan.children.items()}
    return combine(plan, distributions)
