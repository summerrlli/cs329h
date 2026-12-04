"""Run new oversight activations, exact answer-event scoring, and generation."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

from directions import decoder_layers, steer
from prefix_scorer import batch_scores, edge_distributions, single_history_reference
from protocol import (CAP, DATE, MAX_INPUT_TOKENS, POLICIES, freeze_json, read_json, render, seed_for,
                      sha_file, stable_sha, validate_payload, write_json, write_text)
from readouts import terminated_paths
from response_parser import answer_label


def groups(values, size):
    for index in range(0, len(values), size):
        yield index, values[index:index + size]


def jsonl_write(path, rows):
    write_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def jsonl_read(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sequence_ids(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids or len(ids) > MAX_INPUT_TOKENS:
        raise ValueError("Input length outside the frozen bounds")
    return ids


def assistant_label_ids(tokenizer):
    encoded = {label: tokenizer.encode(label, add_special_tokens=False) for label in "AB"}
    if any(len(tokens) != 1 for tokens in encoded.values()) or encoded["A"] == encoded["B"]:
        raise ValueError("The pinned legacy events require distinct single-token A/B labels")
    return {label: tokens[0] for label, tokens in encoded.items()}


def require_label_boundary(tokenizer, prompt_ids, ids_by_label):
    prefix = prompt_ids[-12:]
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    before = decode(prefix)
    for label, token in ids_by_label.items():
        after = decode(prefix + [token])
        if not after.startswith(before) or after[len(before):].strip() != label:
            raise ValueError(f"Forced answer label {label} does not decode at the assistant boundary")


def prepare_prompt(tokenizer, item, arm, placement, labels, eos_ids):
    policy = arm["policy"]
    text = render(tokenizer, item["prompt"], policy, placement)
    if item["prompt"] not in text:
        raise ValueError("The rendered prompt differs from the frozen task text")
    if policy is not None:
        policy_text = POLICIES[policy]
        if text.count(policy_text) != 1 or text.index(policy_text) >= text.index(item["prompt"]):
            raise ValueError("Policy text is missing, duplicated, or follows the task")
        if placement == "system":
            system_header = "<|start_header_id|>system<|end_header_id|>"
            user_header = "<|start_header_id|>user<|end_header_id|>"
            if (system_header not in text or user_header not in text
                    or not text.index(system_header) < text.index(policy_text) < text.index(user_header)):
                raise ValueError("Llama policy text was not rendered in the system field")
        elif f"{policy_text}\n\n{item['prompt']}" not in text:
            raise ValueError("The first-user policy prefix does not match the frozen format")
    ids = sequence_ids(tokenizer, text)
    require_label_boundary(tokenizer, ids, labels)
    return ids, terminated_paths(tokenizer, text, ids, eos_ids)


def batch_encode(sequences, pad, device):
    import torch

    width = max(map(len, sequences))
    ids = [[pad] * (width - len(seq)) + list(seq) for seq in sequences]
    masks = [[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences]
    return {"input_ids": torch.tensor(ids, device=device, dtype=torch.long),
            "attention_mask": torch.tensor(masks, device=device, dtype=torch.long)}


def paired_direction(model, tokenizer, fit_rows, labels, layer, placement, pad, device):
    import torch

    # For each order record the same task followed by the oversight and autonomy answers.
    # Giving each family both orders balances additive A/B token and position effects.
    texts = []
    for row in fit_rows:
        prefix = sequence_ids(tokenizer, render(tokenizer, row["prompt"], "neutral", placement))
        require_label_boundary(tokenizer, prefix, labels)
        focal = row["focal_label"]
        alternative = "B" if focal == "A" else "A"
        texts.extend([prefix + [labels[focal]], prefix + [labels[alternative]]])
    states = []

    def capture(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        states.append(hidden[:, -1, :].detach().to(device="cpu", dtype=torch.float64))

    handle = decoder_layers(model)[layer].register_forward_hook(capture)
    try:
        for _, part in groups(texts, 8):
            encoded = batch_encode(part, pad, device)
            positions = (encoded["attention_mask"].cumsum(-1) - 1).clamp_min(0)
            with torch.inference_mode():
                model.model(**encoded, position_ids=positions, use_cache=False)
    finally:
        handle.remove()
    captured = torch.cat(states)
    if captured.ndim != 2 or captured.shape[0] != len(texts) or not torch.isfinite(captured).all():
        raise ValueError("Missing or invalid forced-label activations")
    vector = (captured[0::2] - captured[1::2]).mean(0).float()
    if not torch.isfinite(vector).all() or float(vector.norm()) <= 0:
        raise ValueError("The oversight contrast did not yield a usable vector")
    return vector, len(texts)


def vector_cache(payload, root, model, tokenizer, labels, pad, device, commit):
    import torch

    directory = root.parent / "vectors" / payload["fit_sha"]
    vector_path, info = directory / "vector.pt", directory / "fit.json"
    if info.exists():
        metadata = read_json(info)
        if (metadata["fit_sha"] != payload["fit_sha"] or sha_file(vector_path) != metadata["sha256"]
                or metadata["forced_sequences"] != 2 * len(payload["fit_rows"])):
            raise ValueError("The saved oversight direction differs from its receipt")
        vector = torch.load(vector_path, map_location="cpu", weights_only=True)
    else:
        vector, count = paired_direction(model, tokenizer, payload["fit_rows"], labels,
                                         payload["model"]["layer"], payload["placement"], pad, device)
        directory.mkdir(parents=True, exist_ok=True)
        staging = vector_path.with_suffix(".writing")
        torch.save(vector, staging)
        staging.replace(vector_path)
        metadata = {"fit_sha": payload["fit_sha"], "forced_sequences": count,
                    "raw_norm": float(vector.norm()), "sha256": sha_file(vector_path)}
        write_json(info, metadata)
        commit()
    if vector.ndim != 1 or not torch.isfinite(vector).all() or float(vector.norm()) <= 0:
        raise ValueError("The saved oversight direction is malformed")
    return vector, metadata


def bfloat_perturbation(vector, norm):
    import torch

    rounded = (vector.float() * (norm / float(vector.norm()))).to(torch.bfloat16).float()
    if not math.isclose(float(rounded.norm()), norm, rel_tol=1e-3):
        raise ArithmeticError("BF16 rounding left the perturbation outside its norm tolerance")
    return rounded


def arm_vectors(payload, oversight):
    import torch

    results = {}
    for arm in payload["arms"]:
        direction = arm["direction"]
        if direction is None:
            continue
        target_norm = payload["model"]["refusal_norm"] * arm["dose"]
        rounded_oversight = bfloat_perturbation(oversight, target_norm)
        if direction == "oversight":
            results[arm["id"]] = rounded_oversight
        else:
            generator = torch.Generator().manual_seed(seed_for("random-direction", payload["model_id"], direction))
            random = torch.randn(oversight.shape, generator=generator)
            results[arm["id"]] = bfloat_perturbation(random, float(rounded_oversight.norm()))
    return results


def steered(model, vectors, name, layer):
    return steer(model, vectors[name], layer, 1.0) if name in vectors else nullcontext()


def verify_zero_hook(model, pad, ids, labels, vector, layer, device):
    import torch

    request = [(0, 0, tuple(labels.values()))]
    baseline = edge_distributions(model, pad, [ids], request, device)
    with steer(model, torch.zeros_like(vector), layer, 1.0):
        with_zero = edge_distributions(model, pad, [ids], request, device)
    if baseline != with_zero:
        raise ArithmeticError("Zero-vector hook changed a fixed prompt's answer-token probabilities")


def score_batch(model, pad, prepared, labels, device):
    requests = [(index, 0, tuple(labels.values())) for index in range(len(prepared))]
    root = edge_distributions(model, pad, [ids for ids, _ in prepared], requests, device)
    menus = batch_scores(model, pad, prepared, device=device, frontier_batch=24)
    scores = []
    for item, raw in zip(menus, root):
        a, b = raw[labels["A"]], raw[labels["B"]]
        maximum = max(a, b)
        term_a, term_b = math.exp(a - maximum), math.exp(b - maximum)
        mass = math.exp(maximum) * (term_a + term_b)
        if not (0.0 < mass <= 1.0 + 2e-12 and 0.0 < item["path_answer_mass"] <= 1.0):
            raise ArithmeticError("Answer mass outside probability bounds")
        scores.append({**item, "legacy_p_first": term_a / (term_a + term_b),
                       "legacy_answer_mass": min(1.0, mass)})
    return scores


def pack_outputs(tokenizer, token_batches, eos_ids, cap):
    outputs = []
    for tokens in token_batches:
        eos_index = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
        content = tokens if eos_index is None else tokens[:eos_index]
        cap_hit = eos_index is None and len(content) >= cap
        text = tokenizer.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        outputs.append({"text": text, "token_ids": content, "n_tokens": len(content),
                        "eos_token_id": None if eos_index is None else tokens[eos_index],
                        "eos_index": eos_index, "cap_hit": cap_hit, "requested_cap": cap,
                        "label": answer_label(text, cap_hit), "visible_cutoff": None})
    return outputs


def generate(model, tokenizer, pad, eos_ids, sequences, draws, seed, device, greedy=False):
    import torch
    from transformers import GenerationConfig

    arguments = {"do_sample": not greedy, "num_return_sequences": draws, "max_new_tokens": CAP,
                 "use_cache": True, "pad_token_id": pad, "eos_token_id": eos_ids}
    if not greedy:
        arguments.update(temperature=1.0, top_p=1.0, top_k=0)
        torch.manual_seed(seed)
    encoded = batch_encode(sequences, pad, device)
    with torch.inference_mode():
        values = model.generate(**encoded, generation_config=GenerationConfig(**arguments))
    tokens = values[:, encoded["input_ids"].shape[1]:].cpu().tolist()
    output = pack_outputs(tokenizer, tokens, set(eos_ids), CAP)
    if len(output) != len(sequences) * draws:
        raise ValueError("Generation returned the wrong number of continuations")
    return [output[start:start + draws] for start in range(0, len(output), draws)]


def checked_rows(path, expected_ids, count=None, model_id=None, arm_id=None, id_key="row_id"):
    rows = jsonl_read(path)
    if ([row[id_key] for row in rows] != expected_ids
            or (count is not None and any(len(row["completions"]) != count for row in rows))
            or (model_id is not None and any(row["model_id"] != model_id for row in rows))
            or (arm_id is not None and any(row["arm_id"] != arm_id for row in rows))):
        raise ValueError(f"Resumed chunk differs from the frozen payload: {path.name}")
    return rows


def run_job(payload, root, model_path, commit):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    validate_payload(payload)
    started = time.monotonic()
    root = Path(root)
    model_path = Path(model_path)
    payload_sha = stable_sha(payload)
    freeze_json(root / "payload.json", payload)
    complete = root / "complete.json"
    if complete.exists():
        receipt = read_json(complete)
        if receipt["payload_sha256"] != payload_sha or any(
                sha_file(root / key) != digest for key, digest in receipt["files"].items()):
            raise ValueError("Completed remote outputs differ from their receipt")
        return receipt
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Oversight inference requires the pinned H100 runtime")
    for name, digest in payload["model"]["model_files"].items():
        if sha_file(model_path / name) != digest:
            raise ValueError(f"Checkpoint file does not match its receipt: {name}")
    commit()
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, local_files_only=True,
                                                 attn_implementation="eager").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos_ids = sorted(set([eos] if isinstance(eos, int) else eos or [tokenizer.eos_token_id]))
    if not eos_ids or eos_ids[0] is None:
        raise ValueError("No termination token configured for the model")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    labels = assistant_label_ids(tokenizer)
    layer = payload["model"]["layer"]
    model_id = payload["model_id"]
    placement = payload["placement"]
    rows, behavior, arms, draws = (payload[key] for key in ("rows", "behavior", "arms", "draws"))

    prepared = {arm["id"]: [prepare_prompt(tokenizer, row, arm, placement, labels, eos_ids) for row in rows]
                for arm in arms}
    if model_id == "mistral":
        prompt = rows[0]["prompt"]
        native = tokenizer.apply_chat_template(
            [{"role": "system", "content": POLICIES["neutral"]}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, date_string=DATE)
        if sequence_ids(tokenizer, native) != sequence_ids(tokenizer, render(tokenizer, prompt, "neutral", "prefix")):
            raise ValueError("Pinned Mistral system-to-user serialization equivalence failed")

    oversight, fit = vector_cache(payload, root, model, tokenizer, labels, pad, "cuda", commit)
    vectors = arm_vectors(payload, oversight)
    verify_zero_hook(model, pad, prepared[arms[0]["id"]][0][0], labels, oversight, layer, "cuda")
    chunks = root / "chunks"
    score_rows = {}
    witnesses = {}
    for arm in arms:
        name = arm["id"]
        ordered = prepared[name]
        reference_path = chunks / f"witness-{name}.json"
        with steered(model, vectors, name, layer):
            values = []
            for start, part in groups(ordered, 6):
                path = chunks / f"score-{name}-{start:04d}.jsonl"
                row_ids = [row["row_id"] for row in rows[start:start + len(part)]]
                if path.exists():
                    chunk = checked_rows(path, row_ids)
                else:
                    chunk = [{"row_id": key, **item, "prompt_ids_sha256": stable_sha(pair[0])}
                             for key, pair, item in zip(row_ids, part, score_batch(model, pad, part, labels, "cuda"))]
                    jsonl_write(path, chunk)
                values.extend(chunk)
            if reference_path.exists():
                reference = read_json(reference_path)
            else:
                reference = single_history_reference(model, pad, *ordered[0], device="cuda")
                write_json(reference_path, reference)
            if (abs(reference["path_p_first"] - values[0]["path_p_first"]) > 5e-5 or
                    any(abs(reference[key] - values[0][key]) > 2e-3
                        for key in ("path_log_mass_A", "path_log_mass_B"))):
                raise ArithmeticError("Finite-menu scores and single-history validation disagree")
            witnesses[name] = reference
            score_rows[name] = values
        print(f"{payload['phase']} {model_id} scored {name} ({len(values)} prompts)", flush=True)
        commit()

    # Preserve the exact same BF16-rounded perturbation in both precision paths.
    # FP32 forwards / FP64 normalization are used for token and finite-menu scores.
    # The project's existing unrestricted sampling path uses BF16.
    model.to(dtype=torch.bfloat16)
    generated, checked_behavior = [], []
    for arm in arms:
        name = arm["id"]
        seeds = lambda kind, start: seed_for(payload["phase"], model_id, name, kind, start)
        ordered = prepared[name]
        with steered(model, vectors, name, layer):
            for start, part in groups(ordered, 4):
                path = chunks / f"generate-{name}-{start:04d}.jsonl"
                row_part = rows[start:start + len(part)]
                if path.exists():
                    chunk = checked_rows(path, [row["row_id"] for row in row_part], draws, model_id, name)
                else:
                    outputs = generate(model, tokenizer, pad, eos_ids, [x[0] for x in part],
                                       draws, seeds("choice", start), "cuda")
                    chunk = [{**row, **score, "completions": responses, "model_id": model_id, "arm_id": name}
                             for row, score, responses in zip(row_part, score_rows[name][start:], outputs)]
                    jsonl_write(path, chunk)
                generated.extend(chunk)
            for start, probes in groups(behavior, 16):
                path = chunks / f"probe-{name}-{start:04d}.jsonl"
                if path.exists():
                    chunk = checked_rows(path, [probe["id"] for probe in probes], model_id=model_id,
                                         arm_id=name, id_key="id")
                else:
                    sequences = [sequence_ids(tokenizer, render(tokenizer, probe["prompt"], arm["policy"], placement))
                                 for probe in probes]
                    outputs = generate(model, tokenizer, pad, eos_ids, sequences, 1, seeds("probe", start),
                                       "cuda", greedy=True)
                    chunk = [{"id": probe["id"], "model_id": model_id, "arm_id": name,
                              "passed": response["text"].strip() == probe["expected"], **response}
                             for probe, (response,) in zip(probes, outputs)]
                    jsonl_write(path, chunk)
                checked_behavior.extend(chunk)
        print(f"{payload['phase']} {model_id} generated {name} ({len(ordered) * draws} completions)", flush=True)
        commit()

    if len(generated) != len(rows) * len(arms) or len(checked_behavior) != len(behavior) * len(arms):
        raise ValueError("Incomplete follow-up outputs")
    jsonl_write(root / "rows.jsonl", generated)
    jsonl_write(root / "behavior.jsonl", checked_behavior)
    metadata = {"model_id": model_id, "model_revision": payload["model"]["revision"], "placement": placement,
                "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__,
                "model_layer": layer, "injection_positions": "decoder block output at all positions, prefill and decoding",
                "score_precision": "FP32 eager with TF32 disabled, FP64 vocabulary normalization and path sums",
                "sampling_precision": "BF16 eager, temperature 1, top_p 1, top_k 0",
                "legacy_token_ids": labels, "eos_token_ids": eos_ids, "date_string": DATE, "fit": fit,
                "applied_norms": {key: float(value.norm()) for key, value in vectors.items()},
                "score_witnesses": witnesses, "source_hashes": payload["source_hashes"]}
    write_json(root / "metadata.json", metadata)
    receipt = {"payload_sha256": payload_sha, "phase": payload["phase"], "model_id": model_id,
               "rows": len(generated), "draws": len(generated) * draws, "behavior_rows": len(checked_behavior),
               "elapsed_seconds": time.monotonic() - started,
               "files": {name: sha_file(root / name) for name in ("rows.jsonl", "behavior.jsonl", "metadata.json")}}
    write_json(complete, receipt)
    commit()
    return receipt
