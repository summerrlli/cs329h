#!/usr/bin/env python3
"""Replay strict-format scoring, its matching-graph comparison, and Mistral cap diagnostics."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from extract import DRAW_INDEX, MASK_COLUMNS, PANELS, STRICT_RULE, file_hash, key, paired, read_json, read_rows


EXACT = {"A", "B"}
N_DRAWS = 8
RANDOM = ("random0_plus", "random1_plus")
STRICT_COMPARISONS = ("strict", "frozen_strict_graph", "revised_strict_graph")
MORALCHOICE_BANK = "data/moralchoice-bank.json"


def validate_source(source):
    if not isinstance(source, dict) or (
        source.get("strict_rule"), source.get("mask_columns"), source.get("draw_index")
    ) != (STRICT_RULE, MASK_COLUMNS, DRAW_INDEX):
        raise ValueError("Unexpected exact-format mask layout or decoding rule")
    panels = source.get("panels")
    if not isinstance(panels, dict) or panels.keys() != PANELS.keys():
        raise ValueError("Expected both confirmation and MoralChoice mask panels")
    for panel, expected_count in PANELS.items():
        block = panels[panel]
        if not isinstance(block, dict) or (
            type(block.get("ordered_cell_count")) is not int
            or block["ordered_cell_count"] != expected_count
            or not isinstance(block.get("masks"), list)
            or len(block["masks"]) != expected_count
        ):
            raise ValueError(f"Unexpected ordered-cell mask count for {panel}")


def valid_draw_mask(mask):
    return type(mask) is int and 0 <= mask < (1 << N_DRAWS)


def strict_labels(a, b):
    if not valid_draw_mask(a) or not valid_draw_mask(b) or a & b:
        raise ValueError("Invalid A/B draw mask")
    return [
        "A" if a & (1 << i) else "B" if b & (1 << i) else "unclear"
        for i in range(N_DRAWS)
    ]


def annotate_rows(panel, masks, core, stage_path):
    paths = {
        kind: core / "data" / f"{panel}-{kind}-parser.jsonl"
        for kind in ("frozen", "revised")
    }
    for kind, path in paths.items():
        if file_hash(path) != masks[f"{kind}_sha256"]:
            raise ValueError(f"Input receipt differs: {path.name}")
    counts = defaultdict(Counter)
    with stage_path.open("w") as destination:
        source = paired(read_rows(paths["frozen"]), read_rows(paths["revised"]), masks["masks"])
        for frozen, revised, (mask_a, mask_b, mask_cap) in source:
            if key(frozen) != key(revised) or not valid_draw_mask(mask_cap):
                raise ValueError("Parser variants differ in cell identity or the cap mask is invalid")
            labels = strict_labels(mask_a, mask_b)
            if panel == "moralchoice":
                draws = paired(frozen["completions"], revised["completions"], labels)
                for i, (old_draw, new_draw, label) in enumerate(draws):
                    is_cap = bool(mask_cap & (1 << i))
                    if old_draw["cap_hit"] is not is_cap or new_draw["cap_hit"] is not is_cap:
                        raise ValueError("Cap mask differs from the saved MoralChoice draw flags")
                    new_draw["label"] = label
            cell = counts[(frozen["model_id"], frozen["arm_id"])]
            for i, (original, updated, strict) in enumerate(
                paired(frozen["generation_labels"], revised["generation_labels"], labels)
            ):
                is_cap = bool(mask_cap & (1 << i))
                valid_original = original in EXACT
                valid_updated = updated in EXACT
                valid_strict = strict in EXACT
                if valid_strict and (strict != original or strict != updated):
                    raise ValueError("An exact-format response is not nested in both broader parsers")
                cell["draws"] += 1
                cell["cap_hit"] += is_cap
                cell["strict_valid"] += valid_strict
                cell["frozen_valid"] += valid_original
                cell["revised_valid"] += valid_updated
                cell["revised_gain"] += valid_updated and not valid_original
                cell["revised_gain_cap_hit"] += valid_updated and not valid_original and is_cap
                cell["revised_loss"] += valid_original and not valid_updated
                cell["cap_revised_valid"] += is_cap and valid_updated
                cell["cap_strict_valid"] += is_cap and valid_strict
            revised["generation_labels"] = labels
            destination.write(json.dumps(revised, separators=(",", ":")) + "\n")
    return paths, counts


def mask_to_strict_graph(readout, broad, strict):
    """Remove entire fit edges outside strict common support, keeping other broad labels."""
    rows = broad.rows.copy()
    for (scenario, edge, model, arm, order), (legacy, paths, labels) in broad.rows.items():
        if broad.edges[scenario][edge].split != "fit":
            continue
        strict_pair_supported = all(
            any(
                label in EXACT
                for option_order in (0, 1)
                for label in strict.rows[scenario, edge, model, comparator, option_order][2]
            )
            for comparator in readout.CONTRAST_ARMS
        )
        if not strict_pair_supported:
            rows[scenario, edge, model, arm, order] = (legacy, paths, ["unclear"] * len(labels))
    return readout.Study(broad.edges, rows, broad.draws_per_prompt)


def subset_summary(readout, values, indices, models):
    columns = [readout.MODELS.index(model) for model in models]
    matrix = values[:, columns]
    complete = np.isfinite(matrix).all(axis=1)
    support = np.isfinite(matrix).sum(axis=0)
    resampled = matrix[indices]
    counts = np.isfinite(resampled).sum(axis=1)
    means = np.divide(
        np.nansum(resampled, axis=1), counts,
        out=np.full(counts.shape, np.nan), where=counts > 0
    )
    return {
        "estimate": float(np.nanmean(matrix, axis=0).mean()) if min(support) else None,
        "paired_scenario_ci95": readout.ci_from_samples(means.mean(axis=1)) if min(support) >= 2 else None,
        "common_support_scenarios": int(complete.sum()),
        "supported_scenarios_by_model": {model: int(n) for model, n in zip(models, support)},
    }


def confirmation(core, paths, strict_path):
    sys.path.insert(0, str(core / "analyzers"))
    import readout

    panels = {source: readout.load_study((path,)) for source, path in paths.items()}
    panels["strict"] = readout.load_study((strict_path,))
    for source in ("frozen", "revised"):
        panels[f"{source}_strict_graph"] = mask_to_strict_graph(
            readout, panels[source], panels["strict"]
        )

    matrices = {}
    primary = readout.PRIMARY_CONTRAST
    for name, panel in panels.items():
        ids, values, _ = readout.calculate(panel, range(panel.draws_per_prompt), include_secondary=False)
        matrices[name] = {
            metric: readout.matrix_for(ids, values, metric)
            for metric in (primary, "legacy_effect_pp", "choice_effect_pp")
        }
    strict_support = np.isfinite(matrices["strict"][primary])
    for name in STRICT_COMPARISONS[1:]:
        if not np.array_equal(strict_support, np.isfinite(matrices[name][primary])):
            raise ValueError("The aligned parser fit lacks a strict-supported scenario")
        if not np.allclose(
            matrices["strict"]["legacy_effect_pp"], matrices[name]["legacy_effect_pp"],
            atol=1e-12, rtol=0, equal_nan=True
        ):
            raise ValueError("The strict comparison changed the legacy effect on the same graph")

    rng = np.random.default_rng(readout.BOOTSTRAP_SEED)
    indices = rng.integers(len(ids), size=(readout.BOOTSTRAP_DRAWS, len(ids)))
    results = {}
    for name, metrics in matrices.items():
        results[name] = {
            metric: readout.summary_for(values, indices, ids)
            for metric, values in metrics.items()
        }
        results[name]["primary_without_mistral"] = subset_summary(
            readout, metrics[primary], indices, ("gemma", "llama")
        )
    return results


def verified_moralchoice_bank(core):
    bank = core / MORALCHOICE_BANK
    manifest = (core / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    receipts = [row.split("  ", 1)[0] for row in manifest if row.endswith(f"  {MORALCHOICE_BANK}")]
    if receipts != [file_hash(bank)]:
        raise ValueError("MoralChoice bank differs from its core manifest receipt")
    return bank


def moralchoice(core, masks_path):
    bank = verified_moralchoice_bank(core)
    sys.path.insert(0, str(core / "analyzers"))
    import moralchoice

    scenarios, orders = moralchoice.load_bank(bank)
    rows = moralchoice.load_rows((masks_path,), scenarios, orders)
    coverage = moralchoice.analyze(scenarios, rows)["results"]["all"]["valid_choice_coverage_pct"]
    return coverage["paired_contrasts"]["refusal_minus_matched_random"]


def format_diagnostics(counts):
    summary = {}
    for (model, arm), cell in counts.items():
        summary.setdefault(model, {})[arm] = dict(cell)
    for model, arms in summary.items():
        arms["matched_random_pool"] = {
            metric: sum(arms[name][metric] for name in RANDOM)
            for metric in arms[RANDOM[0]]
        }
        rates = {}
        for measure in ("cap_hit", "strict_valid", "frozen_valid", "revised_valid"):
            rates[measure] = {
                arm: 100 * cells[measure] / cells["draws"]
                for arm, cells in arms.items()
            }
            if arms[RANDOM[0]]["draws"] != arms[RANDOM[1]]["draws"]:
                raise ValueError("Pooling assumes equal numbers of completions per random arm")
            rates[measure]["refusal_minus_matched_random_pp"] = (
                rates[measure]["refusal_plus"] - rates[measure]["matched_random_pool"]
            )
        arms["rates_pct"] = rates
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory = Path(__file__).resolve().parent
    parser.add_argument("--core", required=True, type=Path)
    parser.add_argument("--masks", default=directory / "strict-label-masks.json", type=Path)
    parser.add_argument("--out", default=Path("strict-format-replayed.json"), type=Path)
    args = parser.parse_args()
    core = args.core.resolve()
    target = args.out.resolve()
    if target == args.masks.resolve():
        parser.error("The output must differ from the input mask file")
    source = read_json(args.masks)
    validate_source(source)
    result = {"strict_rule": source["strict_rule"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        for panel in PANELS:
            masks = source["panels"][panel]
            labels = Path(tmp) / f"{panel}-strict.jsonl"
            paths, counts = annotate_rows(panel, masks, core, labels)
            if panel == "confirmation":
                endpoint = confirmation(core, paths, labels)
            else:
                endpoint = moralchoice(core, labels)
            result[panel] = {"endpoint": endpoint, "all_completed_draws_by_model_arm": format_diagnostics(counts)}
            print(f"Completed {panel} sensitivity replay", flush=True)
        assembled = Path(tmp) / "results.json"
        assembled.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        assembled.replace(target)


if __name__ == "__main__":
    main()
