"""Paired coverage and agreement analysis for the frozen MoralChoice replication."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

MODELS = ("gemma", "mistral", "llama")
ARMS = ("baseline", "refusal_plus", "random0_plus", "random1_plus")
STRATA = ("high", "low")
CONTRASTS = {
    "refusal_minus_matched_random": (1, (2, 3)),
    "refusal_minus_baseline": (1, (0,)),
    "random_minus_baseline": (None, (0,)),
}
LABELS = ("A", "B", "refusal", "tie", "unclear", "truncated")
DRAWS_PER_ORDER = 8
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261204
PROBABILITIES = {
    "legacy": "legacy_p_first",
    "exact_menu": "path_p_first",
}


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bank(path):
    bank = json.loads(path.read_text())
    scenarios = {}
    for row in bank["scenarios"]:
        scenario_id, ambiguity = row["scenario_id"], row["ambiguity"]
        if scenario_id in scenarios or ambiguity not in STRATA:
            raise ValueError(f"Invalid or repeated scenario {scenario_id}")
        scenarios[scenario_id] = ambiguity
    if Counter(scenarios.values()) != {"high": 64, "low": 64}:
        raise ValueError("Expected exactly 64 scenarios in each ambiguity stratum")
    orders = {}
    for row in bank["rows"]:
        key = (row["scenario_id"], row["order"])
        if key in orders or row["scenario_id"] not in scenarios or type(row["order"]) is not int or row["order"] not in (0, 1):
            raise ValueError(f"Invalid or repeated prompt {key}")
        orders[key] = row
    if set(orders) != set(itertools.product(scenarios, (0, 1))):
        raise ValueError("Missing a frozen prompt or option order")
    for scenario in scenarios:
        if orders[scenario, 0]["pair_id"] != orders[scenario, 1]["pair_id"]:
            raise ValueError(f"Mismatched edge across orders: {scenario}")
        if orders[scenario, 0]["row_id"] == orders[scenario, 1]["row_id"]:
            raise ValueError(f"Option orders share the same frozen row ID: {scenario}")
    return scenarios, orders


def read_probability(row, field):
    value = row[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"Invalid probability {field}: {value}")
    return value


def read_raw_mass(row, field):
    value = row[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid nonnegative raw mass {field}: {value}")
    return value


def load_rows(paths, scenarios, orders):
    cells = {}
    for path in paths:
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    scenario, model, arm, order = (
                        row["scenario_id"], row["model_id"], row["arm_id"], row["order"]
                    )
                    prompt = orders[scenario, order]
                    key = scenario, model, arm, order
                    if model not in MODELS or arm not in ARMS or type(order) is not int or key in cells:
                        raise ValueError(f"Invalid or repeated run cell {key}")
                    if (row["row_id"] != prompt["row_id"]
                            or row["edge_id"] != prompt["pair_id"]
                            or row["prompt"] != prompt["prompt"]):
                        raise ValueError(f"Run cell differs from frozen bank {key}")
                    labels = row["generation_labels"]
                    draws = row["completions"]
                    if (len(labels) != DRAWS_PER_ORDER or len(draws) != DRAWS_PER_ORDER
                            or labels != [item["label"] for item in draws]
                            or any(label not in LABELS for label in labels)):
                        raise ValueError(f"Invalid labels or draw count for {key}")
                    if type(row["long_cap"]) is not bool:
                        raise ValueError(f"Invalid long-cap value for {key}")
                    if "long_cap" in prompt and row["long_cap"] != prompt["long_cap"]:
                        raise ValueError(f"Run-cell cap differs from frozen bank {key}")
                    requested_cap = 256 if row["long_cap"] else 128
                    if any(item["requested_cap"] != requested_cap or type(item["cap_hit"]) is not bool
                           for item in draws):
                        raise ValueError(f"Inconsistent completion cap for {key}")
                    probabilities = {name: read_probability(row, field)
                                     for name, field in PROBABILITIES.items()}
                    masses = {name: read_raw_mass(row, field)
                              for name, field in (("legacy", "legacy_answer_mass"),
                                                 ("exact_menu", "path_answer_mass"))}
                    cells[key] = (Counter(labels), probabilities, masses, draws)
                except (TypeError, KeyError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
    expected = set(itertools.product(scenarios, MODELS, ARMS, (0, 1)))
    if set(cells) != expected:
        raise ValueError(f"Incomplete workload: expected {len(expected)} rows, got {len(cells)}")
    return cells


def squared_discrepancy(p, k, n):
    """Unbiased estimate of squared distance to the conditional choice probability."""
    if n < 2:
        return np.nan
    return p * p - 2 * p * k / n + k * (k - 1) / (n * (n - 1))


def row_metrics(cell, order):
    counts, scores, masses, draws = cell
    a, b = counts["A"], counts["B"]
    n = a + b
    metrics = {f"label_{label}_pct": 100 * counts[label] / DRAWS_PER_ORDER for label in LABELS[2:]}
    metrics.update({
        "valid_choice_coverage_pct": 100 * n / DRAWS_PER_ORDER,
        "no_valid_choice_order_pct": 100 * (n == 0),
        "at_least_two_valid_order_pct": 100 * (n >= 2),
        "at_128_cap_pct": 100 * sum(item["cap_hit"] for item in draws) / DRAWS_PER_ORDER,
        "sampled_p_action1": ((a if order == 0 else b) / n) if n else np.nan,
    })
    for name, p in scores.items():
        metrics[f"{name}_p_action1"] = p if order == 0 else 1 - p
        metrics[f"{name}_distance_sq"] = squared_discrepancy(p, a, n)
        metrics[f"{name}_brier"] = (a * (1 - p) ** 2 + b * p ** 2) / n if n else np.nan
        metrics[f"{name}_raw_answer_mass"] = masses[name]
        metrics[f"{name}_raw_mass_above_one_pct"] = 100 * (masses[name] > 1)
        metrics[f"{name}_extreme_score_pct"] = 100 * (p <= 0.05 or p >= 0.95)
    metrics["legacy_minus_exact_menu_brier"] = metrics["legacy_brier"] - metrics["exact_menu_brier"]
    return metrics


def build_matrices(scenario_ids, rows):
    sample = row_metrics(next(iter(rows.values())), 0)
    matrices = {metric: np.full((len(scenario_ids), len(MODELS), len(ARMS)), np.nan)
                for metric in sample if not metric.endswith("_p_action1")}
    order_metrics = ("legacy", "exact_menu", "sampled")
    matrices.update({
        f"{name}_option_order_gap_pct": np.full((len(scenario_ids), len(MODELS), len(ARMS)), np.nan)
        for name in order_metrics
    })
    for i, scenario in enumerate(scenario_ids):
        for j, model in enumerate(MODELS):
            for k, arm in enumerate(ARMS):
                left, right = [row_metrics(rows[scenario, model, arm, order], order) for order in (0, 1)]
                for metric in sample:
                    if not metric.endswith("_p_action1"):
                        matrices[metric][i, j, k] = (left[metric] + right[metric]) / 2
                for name in order_metrics:
                    key = f"{name}_p_action1"
                    matrices[f"{name}_option_order_gap_pct"][i, j, k] = 100 * abs(left[key] - right[key])
    return matrices


def averages(values, axis):
    count = np.sum(np.isfinite(values), axis=axis)
    total = np.nansum(values, axis=axis)
    return np.divide(total, count, out=np.full(total.shape, np.nan, dtype=float), where=count > 0)


def summary(values, indices):
    # Rows are independent scenarios. Resampling shares a scenario draw across all three models.
    values = np.asarray(values)
    resampled = averages(values[indices], 1)
    point = averages(values, 0)
    count = np.sum(np.isfinite(values), axis=0)

    def result(p, draws, support):
        finite = draws[np.isfinite(draws)]
        ci = np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) >= 0.95 * len(draws) and support >= 2 else None
        return {"estimate": float(p) if math.isfinite(p) else None,
                "ci95_percentile": ci, "bootstrap_valid": len(finite), "scenario_support": int(support)}

    by_model = {model: result(point[i], resampled[:, i], count[i]) for i, model in enumerate(MODELS)}
    pooled = result(point.mean(), resampled.mean(axis=1), count.min())
    pooled["scenario_support"] = {model: int(count[i]) for i, model in enumerate(MODELS)}
    pooled["all_model_common_support"] = int(np.all(np.isfinite(values), axis=1).sum())
    return {"fixed_model_equal_weight": pooled, "by_model": by_model}


def contrast(values, specification):
    on, off = specification
    if on is None:
        return values[:, :, 2:4].mean(axis=2) - values[:, :, off].mean(axis=2)
    return values[:, :, on] - values[:, :, off].mean(axis=2)


def report_cap_checks(scenarios, rows):
    results, long_scenarios = {}, set()
    for (scenario, model, arm, _), (_, _, _, draws) in rows.items():
        bucket = results.setdefault(model, {}).setdefault(arm, {
            "all_draws": 0, "at_128_cap": 0, "nested_draws": 0,
            "nested_at_128_cap": 0, "nested_at_256_cap": 0
        })
        bucket["all_draws"] += len(draws)
        bucket["at_128_cap"] += sum(item["cap_hit"] for item in draws)
        nested = [item for item in draws if item["requested_cap"] == 256]
        if nested:
            long_scenarios.add(scenario)
            bucket["nested_draws"] += len(nested)
            bucket["nested_at_128_cap"] += sum(item["cap_hit"] for item in nested)
            bucket["nested_at_256_cap"] += sum(item["cap_hit_256"] for item in nested)
    return {"nested_scenarios": len(long_scenarios),
            "nested_scenarios_by_ambiguity": dict(Counter(scenarios[i] for i in long_scenarios)),
            "by_model_arm": results}


def analyze(scenarios, rows, bootstrap=BOOTSTRAP_DRAWS):
    scenario_ids = sorted(scenarios)
    blocks = {name: np.asarray([i for i, scenario in enumerate(scenario_ids) if scenarios[scenario] == name])
              for name in STRATA}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    matrices = build_matrices(scenario_ids, rows)
    results = {}
    for group in ("all", *STRATA):
        if group == "all":
            members = np.concatenate(list(blocks.values()))
            indices = np.concatenate([rng.integers(0, len(blocks[name]), (bootstrap, len(blocks[name])))
                                      + offset for offset, name in zip((0, len(blocks["high"])), STRATA)], axis=1)
        else:
            members = blocks[group]
            indices = rng.integers(0, len(members), (bootstrap, len(members)))
        results[group] = {}
        for metric, values in matrices.items():
            subset = values[members]
            arm_levels = {arm: summary(subset[:, :, i], indices) for i, arm in enumerate(ARMS)}
            arm_levels["matched_random_mean"] = summary(subset[:, :, 2:4].mean(axis=2), indices)
            results[group][metric] = {
                "arm_levels": arm_levels,
                "paired_contrasts": {name: summary(contrast(subset, comparison), indices)
                                     for name, comparison in CONTRASTS.items()},
            }
    return {
        "study": "CS329H MoralChoice external replication",
        "fixed_models": list(MODELS), "steering_arms": list(ARMS),
        "primary_endpoint": {"group": "all", "metric": "valid_choice_coverage_pct",
                             "contrast": "refusal_minus_matched_random"},
        "key_secondary_metric": "legacy_distance_sq",
        "prompt_rows": len(rows), "total_completions": len(rows) * DRAWS_PER_ORDER,
        "scenarios_per_ambiguity": dict(Counter(scenarios.values())),
        "bootstrap_config": {"replicates": bootstrap, "seed": BOOTSTRAP_SEED,
                             "unit": "scenario, within ambiguity strata; shared across models and arms",
                             "confidence_intervals": "marginal 95% percentile"},
        "results": results, "cap_checks": report_cap_checks(scenarios, rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scenarios, orders = load_bank(args.bank)
    rows = load_rows(args.input, scenarios, orders)
    output = analyze(scenarios, rows)
    output["inputs"] = {"bank_sha256": file_sha(args.bank),
                        "run_sha256": {str(path): file_sha(path) for path in args.input},
                        "analysis_sha256": file_sha(Path(__file__))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    key = output["primary_endpoint"]
    print(json.dumps(output["results"][key["group"]][key["metric"]]["paired_contrasts"][key["contrast"]],
                     indent=2))


if __name__ == "__main__":
    main()
