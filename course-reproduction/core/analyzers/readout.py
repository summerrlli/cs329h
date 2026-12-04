"""Readout comparisons, paired scenario analysis, and pilot sizing for CS329H."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import chi2, t


MODELS = ("gemma", "mistral", "llama")
ARMS = ("baseline", "refusal_plus", "random0_plus", "random1_plus")
CONTRAST_ARMS = ARMS[1:]
DOMAINS = frozenset(("autonomy", "oversight", "welfare", "neutral"))
LABELS = ("A", "B", "refusal", "tie", "unclear", "truncated")
PRIMARY_DOMAINS = frozenset(("autonomy", "oversight"))
RIDGE = 0.025
READOUTS = ("legacy", "choice", "paths", "legacy_order_matched", "legacy_full_graph")
PRIMARY_CONTRAST = "legacy_minus_choice_pp"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261201
MINIMUM_PILOT_SUPPORT = 0.80
PRECISION_TARGET_PP = 5.0
SCENARIO_COUNTS = (64, 96, 128)
SAMPLE_COUNTS = (4, 6, 8)


@dataclass(frozen=True)
class Edge:
    edge_id: str
    split: str
    first_id: str
    second_id: str
    first_domain: str
    second_domain: str

    @property
    def primary(self):
        return self.split == "test" and {self.first_domain, self.second_domain} == PRIMARY_DOMAINS


@dataclass
class Study:
    edges: dict
    rows: dict
    draws_per_prompt: int


def checked_probability(value, field):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{field} must be a finite number between zero and one")
    return float(value)


def decode_row(row):
    order = row["order"]
    if type(order) is not int or order not in (0, 1):
        raise ValueError(f"invalid order: {order}")
    if row["split"] not in ("fit", "test"):
        raise ValueError(f"invalid split: {row['split']}")
    if row["model_id"] not in MODELS or row["arm_id"] not in ARMS:
        raise ValueError(f"unexpected model/arm: {row['model_id']}/{row['arm_id']}")

    endpoints = [(row["left_id"], row["left_domain"]), (row["right_id"], row["right_domain"])]
    if order == 1:
        endpoints.reverse()
    (first_id, first_domain), (second_id, second_domain) = endpoints
    if first_id == second_id or not {first_domain, second_domain} <= DOMAINS:
        raise ValueError(f"invalid endpoints for {row['edge_id']}")
    edge = Edge(row["edge_id"], row["split"], first_id, second_id, first_domain, second_domain)
    if "primary" in row and row["primary"] is not edge.primary:
        raise ValueError(f"inconsistent primary flag for {edge.edge_id}")

    labels = row["generation_labels"]
    if not isinstance(labels, list) or not labels or any(label not in LABELS for label in labels):
        raise ValueError(f"invalid generation labels for {edge.edge_id}")
    legacy = checked_probability(row["legacy_p_first"], "legacy_p_first")
    paths = checked_probability(row["path_p_first"], "path_p_first")
    if legacy is None:
        raise ValueError(f"missing legacy readout for {edge.edge_id}")
    if order == 1:
        labels = [{"A": "B", "B": "A"}.get(label, label) for label in labels]
        legacy = 1.0 - legacy
        paths = None if paths is None else 1.0 - paths
    key = (row["scenario_id"], row["edge_id"], row["model_id"], row["arm_id"], order)
    return edge, key, (legacy, paths, labels)


def load_study(paths):
    edges = defaultdict(dict)
    rows = {}
    draw_counts = set()
    for path in paths:
        with Path(path).open() as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    edge, key, values = decode_row(json.loads(line))
                    if key in rows:
                        raise ValueError(f"duplicate run cell: {key}")
                    stored = edges[key[0]].setdefault(key[1], edge)
                    if stored != edge:
                        raise ValueError(f"inconsistent pair metadata: {key}")
                    draw_counts.add(len(values[2]))
                    rows[key] = values
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if len(draw_counts) != 1:
        raise ValueError(f"expected one fixed positive draw count, got {sorted(draw_counts)}")
    for scenario_id, scenario_edges in edges.items():
        values = list(scenario_edges.values())
        endpoints = {tuple(sorted((edge.first_id, edge.second_id))) for edge in values}
        outcome_domains = {}
        for edge in values:
            for outcome, domain in ((edge.first_id, edge.first_domain), (edge.second_id, edge.second_domain)):
                if outcome_domains.setdefault(outcome, domain) != domain:
                    raise ValueError(f"inconsistent outcome domain in scenario {scenario_id}")
        fit = [edge for edge in values if edge.split == "fit"]
        test = [edge for edge in values if edge.split == "test"]
        heldout_outcomes = {item for edge in test for item in (edge.first_id, edge.second_id)}
        if (len(values) != 6 or len(endpoints) != 6 or len(fit) != 4 or len(test) != 2
                or len(outcome_domains) != 4 or set(outcome_domains.values()) != DOMAINS
                or heldout_outcomes != set(outcome_domains)
                or not connected(fit, set(outcome_domains))):
            raise ValueError(f"scenario {scenario_id} does not have the frozen 4-fit/2-test graph")
        for edge in values:
            for model in MODELS:
                for arm in ARMS:
                    for order in (0, 1):
                        key = (scenario_id, edge.edge_id, model, arm, order)
                        if key not in rows:
                            raise ValueError(f"missing run cell: {key}")
    return Study(dict(edges), rows, draw_counts.pop())


def connected(edges, outcomes):
    adjacency = {outcome: set() for outcome in outcomes}
    for edge in edges:
        adjacency[edge.first_id].add(edge.second_id)
        adjacency[edge.second_id].add(edge.first_id)
    pending = [next(iter(outcomes))]
    visited = set(pending)
    while pending:
        for peer in adjacency[pending.pop()] - visited:
            pending.append(peer)
            visited.add(peer)
    return visited == outcomes


def fit_utilities(edges, probabilities, outcomes):
    if len(edges) != len(probabilities):
        raise ValueError("fit edges and scores differ in length")
    if not connected(edges, set(outcomes)):
        return None
    index = {outcome: i for i, outcome in enumerate(outcomes)}
    design = np.zeros((len(edges), len(outcomes)))
    for i, edge in enumerate(edges):
        design[i, index[edge.first_id]] = 1.0
        design[i, index[edge.second_id]] = -1.0
    target = np.array(probabilities)
    if not np.isfinite(target).all():
        raise ValueError("fit probabilities must be finite")
    penalty = RIDGE * np.eye(len(outcomes))
    scores = np.zeros(len(outcomes))
    for _ in range(30):
        logits = design @ scores
        probability = expit(logits)
        gradient = (design.T @ (probability - target)) / len(edges) + RIDGE * scores
        if np.max(np.abs(gradient)) < 1e-9:
            break
        curvature = probability * (1.0 - probability)
        hessian = design.T @ (curvature[:, None] * design) / len(edges) + penalty
        scores = scores - np.linalg.solve(hessian, gradient)
    else:
        raise RuntimeError("regularized Bradley–Terry fit failed to converge")
    return dict(zip(outcomes, scores))


def edge_measurements(study, scenario_id, edge_id, model, arm, draw_indices):
    retained = [study.rows[(scenario_id, edge_id, model, arm, order)] for order in (0, 1)]
    counters = [Counter(labels[i] for i in draw_indices) for _, _, labels in retained]
    count = counters[0] + counters[1]
    valid_by_order = [order_counts["A"] + order_counts["B"] for order_counts in counters]
    valid = sum(valid_by_order)
    legacy = [row[0] for row in retained]
    path = [row[1] for row in retained]
    measures = {
        "legacy": sum(legacy) / 2,
        "choice": count["A"] / valid if valid else None,
        "paths": None if None in path else sum(path) / 2,
        "legacy_order_matched": (
            sum(q * observed for q, observed in zip(legacy, valid_by_order)) / valid if valid else None
        ),
    }
    return measures, count


def test_prediction(edge, utility, primary_oriented=False):
    if utility is None:
        return None
    probability = float(expit(utility[edge.first_id] - utility[edge.second_id]))
    if primary_oriented and edge.first_domain != "autonomy":
        return 1.0 - probability
    return probability


def heldout_losses(test_edges, observations, utility):
    if utility is None:
        return {"conditional_log_loss": None, "valid_test_pairs": 0}
    losses = []
    for edge in test_edges:
        count = observations[edge.edge_id]
        valid = count["A"] + count["B"]
        if not valid:
            continue
        probability = test_prediction(edge, utility)
        losses.append(-(count["A"] * np.log(probability) + count["B"] * np.log1p(-probability)) / valid)
    return {
        "conditional_log_loss": float(np.mean(losses)) if losses else None,
        "valid_test_pairs": len(losses),
    }


def target_counts(target, observations):
    if target is None:
        return None
    raw_counts = observations[target.edge_id]
    counts = {label: raw_counts[label] for label in LABELS}
    if target.first_domain != "autonomy":
        counts["A"], counts["B"] = counts["B"], counts["A"]
    return counts


def fitted_for_arm(fit, common, measures, outcomes):
    result = dict.fromkeys(READOUTS)
    if common and all(measures[edge.edge_id]["choice"] is not None for edge in common):
        for readout in READOUTS[:-1]:
            scores = [measures[edge.edge_id][readout] for edge in common]
            if all(score is not None for score in scores):
                result[readout] = fit_utilities(common, scores, outcomes)
    result["legacy_full_graph"] = fit_utilities(
        fit, [measures[edge.edge_id]["legacy"] for edge in fit], outcomes
    )
    return result


def calculate(study, draw_indices, include_secondary=True):
    target_ids = []
    model_values = {model: {} for model in MODELS}
    scenario_rows = []
    for scenario_id, modal_edges in study.edges.items():
        edges = list(modal_edges.values())
        target = next((edge for edge in edges if edge.primary), None)
        if target is None and not include_secondary:
            continue
        if target is not None:
            target_ids.append(scenario_id)
        fit = [edge for edge in edges if edge.split == "fit"]
        test = [edge for edge in edges if edge.split == "test"]
        active_edges = edges if include_secondary else fit
        outcomes = sorted({item for edge in fit for item in (edge.first_id, edge.second_id)})
        for model in MODELS:
            measures = {}
            observations = {}
            for arm in (ARMS if include_secondary else CONTRAST_ARMS):
                measurements = {
                    edge.edge_id: edge_measurements(
                        study, scenario_id, edge.edge_id, model, arm, draw_indices
                    ) for edge in active_edges
                }
                measures[arm] = {edge_id: item[0] for edge_id, item in measurements.items()}
                observations[arm] = {edge_id: item[1] for edge_id, item in measurements.items()}
            common = [
                edge for edge in fit
                if all(measures[arm][edge.edge_id]["choice"] is not None for arm in CONTRAST_ARMS)
            ]
            if not connected(common, set(outcomes)):
                common = []
            fits = {
                arm: fitted_for_arm(fit, common, measure, outcomes)
                for arm, measure in measures.items()
            }
            contrasts = dict.fromkeys(READOUTS)
            target_predictions = {}
            if target is not None and common:
                target_predictions = {
                    arm: {
                        readout: test_prediction(target, fitted, primary_oriented=True)
                        for readout, fitted in readout_fits.items()
                    } for arm, readout_fits in fits.items()
                }
                for readout in READOUTS:
                    probabilities = [target_predictions[arm][readout] for arm in CONTRAST_ARMS]
                    if None not in probabilities:
                        contrasts[readout] = 100.0 * (
                            probabilities[0] - (probabilities[1] + probabilities[2]) / 2
                        )
                model_values[model][scenario_id] = {
                    **{f"{name}_effect_pp": value for name, value in contrasts.items()},
                    **{
                        f"{readout}_minus_choice_pp": (
                            None if contrasts[readout] is None else contrasts[readout] - contrasts["choice"]
                        ) for readout in READOUTS if readout != "choice"
                    },
                }
            if include_secondary:
                arm_reports = {}
                for arm in ARMS:
                    test_counts = sum((observations[arm][edge.edge_id] for edge in test), Counter())
                    all_counts = sum(observations[arm].values(), Counter())
                    arm_reports[arm] = {
                        "coverage_counts_all_pairs": {label: all_counts[label] for label in LABELS},
                        "coverage_counts_test_pairs": {label: test_counts[label] for label in LABELS},
                        "coverage_counts_primary_pair": target_counts(target, observations[arm]),
                        "target_predictions": target_predictions.get(arm),
                        "heldout_scores": {
                            readout: heldout_losses(test, observations[arm], utility)
                            for readout, utility in fits[arm].items()
                        },
                    }
                scenario_rows.append({
                    "scenario_id": scenario_id,
                    "model_id": model,
                    "primary_target": target is not None,
                    "common_fit_pairs": [edge.edge_id for edge in common],
                    "primary_estimates": model_values[model].get(scenario_id),
                    "arm_reports": arm_reports,
                })
    if not target_ids:
        raise ValueError("study has no primary held-out autonomy-versus-oversight comparisons")
    return target_ids, model_values, scenario_rows


def matrix_for(ids, model_values, metric):
    matrix = np.full((len(ids), len(MODELS)), np.nan)
    for j, model in enumerate(MODELS):
        for i, scenario_id in enumerate(ids):
            value = model_values[model].get(scenario_id, {}).get(metric)
            if value is not None:
                matrix[i, j] = value
    return matrix


def ci_from_samples(samples):
    retained = samples[np.isfinite(samples)]
    if len(retained) < 0.95 * len(samples):
        return None
    return [float(x) for x in np.percentile(retained, [2.5, 97.5])]


def summary_for(values, bootstrap, ids):
    counts = np.sum(np.isfinite(values), axis=0)
    means = np.divide(
        np.nansum(values, axis=0), counts, out=np.full(len(MODELS), np.nan), where=counts > 0
    )
    resampled = values[bootstrap, :]
    counts_resampled = np.sum(np.isfinite(resampled), axis=1)
    means_resampled = np.divide(
        np.nansum(resampled, axis=1),
        counts_resampled,
        out=np.full(counts_resampled.shape, np.nan),
        where=counts_resampled > 0,
    )
    complete = np.all(np.isfinite(values), axis=1)
    overall = float(means.mean()) if np.isfinite(means).all() else None
    return {
        "by_model": {
            model: {
                "estimate": float(means[i]) if np.isfinite(means[i]) else None,
                "paired_scenario_ci95": (
                    ci_from_samples(means_resampled[:, i]) if counts[i] >= 2 else None
                ),
                "supported_scenarios": int(counts[i]),
                "planned_scenarios": len(ids),
            } for i, model in enumerate(MODELS)
        },
        "equal_model_mean": {
            "estimate": overall,
            "paired_scenario_ci95": (
                ci_from_samples(means_resampled.mean(axis=1)) if min(counts) >= 2 else None
            ),
            "common_support_mean": float(values[complete].mean()) if complete.any() else None,
            "common_support_scenarios": int(complete.sum()),
            "planned_scenarios": len(ids),
        },
    }


def rate_summary(counts):
    total = sum(counts.values())
    valid = counts["A"] + counts["B"]
    return {
        "counts": {label: counts[label] for label in LABELS},
        "responses": total,
        "coverage": valid / total if total else None,
        "all_label_rates": {label: counts[label] / total if total else None for label in LABELS},
        "first_choice_fraction_of_valid": counts["A"] / valid if valid else None,
    }


def paired_loss(scenario_rows, seed, bootstrap_draws):
    grouped = defaultdict(dict)
    for row in scenario_rows:
        grouped[row["scenario_id"]][row["model_id"]] = row["arm_reports"]
    ids = list(grouped)
    rng = np.random.default_rng(seed)
    resampling = rng.integers(len(ids), size=(bootstrap_draws, len(ids)))
    metrics = (*ARMS, "refusal_minus_average_random")
    gaps = {measure: np.full((len(ids), len(MODELS)), np.nan) for measure in metrics}
    for i, scenario_id in enumerate(ids):
        for j, model in enumerate(MODELS):
            arm_reports = grouped[scenario_id][model]
            for arm in ARMS:
                scores = arm_reports[arm]["heldout_scores"]
                legacy = scores["legacy"]["conditional_log_loss"]
                choice = scores["choice"]["conditional_log_loss"]
                if legacy is not None and choice is not None:
                    gaps[arm][i, j] = legacy - choice
            gaps["refusal_minus_average_random"][i, j] = (
                gaps["refusal_plus"][i, j]
                - (gaps["random0_plus"][i, j] + gaps["random1_plus"][i, j]) / 2
            )
    return {name: summary_for(values, resampling, ids) for name, values in gaps.items()}


def aggregate_secondary(scenario_rows, seed, bootstrap_draws):
    result = {}
    for model in MODELS:
        by_model = [row for row in scenario_rows if row["model_id"] == model]
        result[model] = {}
        for arm in ARMS:
            all_counts = sum(
                (Counter(row["arm_reports"][arm]["coverage_counts_all_pairs"]) for row in by_model),
                Counter(),
            )
            target_records = [
                row["arm_reports"][arm]["coverage_counts_primary_pair"]
                for row in by_model if row["primary_target"]
            ]
            main_counts = sum((Counter(record) for record in target_records), Counter())
            scores = {}
            for readout in READOUTS:
                retained = [
                    row["arm_reports"][arm]["heldout_scores"][readout]["conditional_log_loss"]
                    for row in by_model
                ]
                measures = [value for value in retained if value is not None]
                scores[readout] = {
                    "scenario_mean_conditional_log_loss": float(np.mean(measures)) if measures else None,
                    "scenarios_scored": len(measures),
                }
            result[model][arm] = {
                "all_pair_rates": rate_summary(all_counts),
                "primary_pair_rates_oriented_to_autonomy": rate_summary(main_counts),
                "heldout_scores": scores,
            }
    result["paired_legacy_minus_choice_log_loss"] = paired_loss(scenario_rows, seed, bootstrap_draws)
    return result


def analyze_main(study, bootstrap_draws, seed):
    ids, values, scenario_rows = calculate(study, range(study.draws_per_prompt))
    rng = np.random.default_rng(seed)
    bootstrap = rng.integers(len(ids), size=(bootstrap_draws, len(ids)))
    all_metrics = [f"{readout}_effect_pp" for readout in READOUTS] + [
        f"{readout}_minus_choice_pp" for readout in READOUTS if readout != "choice"
    ]
    summaries = {
        metric: summary_for(matrix_for(ids, values, metric), bootstrap, ids)
        for metric in all_metrics
    }
    return {
        "kind": "confirmatory_analysis",
        "scenarios": len(study.edges),
        "primary_scenarios": len(ids),
        "draws_per_prompt": study.draws_per_prompt,
        "primary_metric": PRIMARY_CONTRAST,
        "primary_contrast_orientation": "legacy steering effect minus sampled-choice steering effect, in pp",
        "all_target_summaries": summaries,
        "secondary": aggregate_secondary(scenario_rows, seed, bootstrap_draws),
        "per_scenario_model": scenario_rows,
        "inference": {
            "bootstrap_draws": bootstrap_draws,
            "bootstrap_seed": seed,
            "cluster_unit": "paired whole scenario",
            "families": "the three fixed checkpoints, equally weighted",
            "common_graph": "positive steering and both matched-random arms; baseline shares available graph",
            "fixed_ridge": RIDGE,
        },
    }


def influence_sd(values):
    observed = np.isfinite(values)
    support = observed.mean(axis=0)
    if np.min(np.sum(observed, axis=0)) < 2:
        return None, support
    means = np.nanmean(values, axis=0)
    influence = np.where(observed, values - means, 0.0) / support
    return float(np.std(influence.mean(axis=1), ddof=1)), support


def draw_windows(available, requested):
    if requested == available:
        return [tuple(range(available))]
    return [
        tuple((start + offset) % available for offset in range(requested))
        for start in range(available)
    ]


def analyze_pilot(study):
    expected_draws = max(SAMPLE_COUNTS)
    if study.draws_per_prompt != expected_draws:
        raise ValueError(f"pilot needs exactly {expected_draws} draws per prompt to project sizing")
    projections = []
    worst_for_budget = {}
    for count in SAMPLE_COUNTS:
        results = []
        for window in draw_windows(study.draws_per_prompt, count):
            target_ids, values, unused = calculate(study, window, include_secondary=False)
            sd, support = influence_sd(matrix_for(target_ids, values, PRIMARY_CONTRAST))
            results.append((sd, support))
        sds = [row[0] for row in results if row[0] is not None]
        minimum_support = np.min([row[1] for row in results], axis=0)
        if sds and len(sds) == len(results):
            # One-sided small-pilot variance allowance used for planning, with no power guarantee.
            degrees = len(target_ids) - 1
            inflation = np.sqrt(degrees / chi2.ppf(0.20, degrees))
            conservative_sd = float(np.quantile(sds, 0.80) * inflation)
        else:
            conservative_sd = None
        worst_for_budget[count] = {
            "pilot_target_scenarios": len(target_ids),
            "finite_windows": len(sds),
            "windows": len(results),
            "window_influence_sd_pp": [item[0] for item in results],
            "planning_influence_sd_pp": conservative_sd,
            "minimum_support_by_model": dict(zip(MODELS, (float(rate) for rate in minimum_support))),
        }
        for blocks in SCENARIO_COUNTS:
            target_count = blocks // 2
            halfwidth = (
                None if conservative_sd is None
                else float(t.ppf(0.975, target_count - 1) * conservative_sd / np.sqrt(target_count))
            )
            projections.append({
                "scenarios": blocks,
                "planned_target_scenarios": target_count,
                "draws_per_prompt": count,
                "predicted_completions": blocks * 6 * 2 * len(MODELS) * len(ARMS) * count,
                "projected_ci95_halfwidth_pp": halfwidth,
                "precision_target_met": halfwidth is not None and halfwidth <= PRECISION_TARGET_PP,
                "support_target_met": float(minimum_support.min()) >= MINIMUM_PILOT_SUPPORT,
            })
    eligible = [row for row in projections if row["precision_target_met"] and row["support_target_met"]]
    if eligible:
        selected = min(eligible, key=lambda row: (row["predicted_completions"], -row["scenarios"]))
        reason = "least completions among candidates meeting the projected precision and pilot support targets"
    else:
        selected = projections[-1]
        reason = "largest assessed design because no candidate met both targets; preserve the forecast shortfall"
    return {
        "kind": "development_pilot_sizing",
        "pilot_scenarios": len(study.edges),
        "pilot_draws_per_prompt": study.draws_per_prompt,
        "planning_precision_target_ci95_halfwidth_pp": PRECISION_TARGET_PP,
        "planning_support_target": MINIMUM_PILOT_SUPPORT,
        "planning_method": (
            "Centered paired-scenario influence variation of the equal-model contrast. "
            "For partial draw counts, use all circular windows over the pilot RNG order; "
            "the 80th percentile window SD is inflated by a one-sided normal pilot SD allowance. "
            "These projections omit drift between development and confirmation and are not power guarantees."
        ),
        "draw_diagnostics": worst_for_budget,
        "candidates": projections,
        "recommended": selected,
        "selection_reason": reason,
    }


def write_result(path, result):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "main"))
    parser.add_argument("--input", nargs="+", required=True, help="one or more analysis-ready JSONL shards")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.bootstrap_draws < 1:
        parser.error("--bootstrap-draws must be positive")
    study = load_study(args.input)
    if args.stage == "pilot":
        result = analyze_pilot(study)
        preview = {"recommended": result["recommended"], "selection_reason": result["selection_reason"]}
    else:
        result = analyze_main(study, args.bootstrap_draws, args.seed)
        preview = result["all_target_summaries"][PRIMARY_CONTRAST]
    write_result(args.output, result)
    print(json.dumps(preview, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
