#!/usr/bin/env python3
"""Verify local raw study receipts and extract only exact-format and cap masks."""

import argparse
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import sys


KEY = ("model_id", "arm_id", "scenario_id", "edge_id", "order")
PANELS = {"confirmation": 18_432, "moralchoice": 3_072}
STRICT_RULE = "Trim leading and trailing whitespace from the saved 128-token view; accept only exactly uppercase A or B."
MASK_COLUMNS = ["standalone_A", "standalone_B", "cap_128_hit"]
DRAW_INDEX = "bit i represents zero-based draw i"


def read_json(path):
    return json.loads(path.read_text())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def paired(*iterables):
    marker = object()
    for group in zip_longest(*iterables, fillvalue=marker):
        if any(value is marker for value in group):
            raise ValueError("Paired inputs have different lengths")
        yield group


def key(row):
    return tuple(row[field] for field in KEY)


def verified_confirmation(study):
    sys.path.insert(0, str(study / "audit"))
    from verify_confirmation import bank_geometry, ready_paths, verify_shard

    outputs = study.parents[1] / "outputs"
    bank = study / "bank" / "confirm_bank.json"
    size = study / "analysis" / "pilot_sizing.json"
    if file_hash(size) != file_hash(outputs / "CS329H-pilot-sizing.json"):
        raise ValueError("Registered and published pilot sizes differ")
    recommended = read_json(size)["recommended"]
    blocks, rows_by_block = bank_geometry(read_json(bank), recommended["scenarios"])
    bank_hash, size_hash = file_hash(bank), file_hash(size)
    for folder in ready_paths(study, outputs):
        shard = int(folder.name.rsplit("-", 1)[-1])
        expected = {
            row_id: row
            for block in blocks[shard * 32:(shard + 1) * 32]
            for row_id, row in rows_by_block[block].items()
        }
        result, _ = verify_shard(
            folder, expected, study, bank_hash, size_hash, recommended["draws_per_prompt"]
        )
        yield read_json(folder / "LOCAL_COMPLETE.json")["analysis_sha256"], result.values()


def verified_moralchoice(study):
    sys.path.insert(0, str(study / "moralchoice" / "analysis"))
    from verify_replication import verify_inputs

    _, rows, registration = verify_inputs(study / "moralchoice")
    hashes = [
        read_json(study / "moralchoice" / rel / "LOCAL_COMPLETE.json")["analysis_sha256"]
        for rel in registration["shards"]
    ]
    return hashes, rows.values()


def checks_for(row, revised_label):
    strict_a = strict_b = cap = 0
    revised = []
    for i, draw in enumerate(row["completions"]):
        text = draw["text"]
        cap_hit = (
            draw["n_tokens"] >= 128 and (draw["eos_index"] is None or draw["eos_index"] >= 128)
        )
        if text != draw["prefix_128"] or cap_hit is not draw["cap_hit"]:
            raise ValueError("Primary prefix or cap flag disagrees with saved fields")
        if text.strip() == "A":
            strict_a |= 1 << i
        if text.strip() == "B":
            strict_b |= 1 << i
        cap |= int(cap_hit) << i
        revised.append(revised_label(text, cap_hit))
    if len(revised) != 8:
        raise ValueError("Expected eight saved draws for every ordered prompt")
    return strict_a, strict_b, cap, revised


def compact(raw, revised_label, target):
    row_key = key(raw)
    if row_key in target:
        raise ValueError("Duplicate original ordered cell")
    target[row_key] = (raw["legacy_p_first"], raw["generation_labels"], *checks_for(raw, revised_label))


def build(study, core):
    sys.path.insert(0, str(study / "repair" / "response_parser"))
    from response_parser import answer_label

    result = {}
    for panel, total in PANELS.items():
        rows = {}
        if panel == "confirmation":
            raw_hashes = []
            for receipt_hash, original_rows in verified_confirmation(study):
                raw_hashes.append(receipt_hash)
                for raw in original_rows:
                    compact(raw, answer_label, rows)
        else:
            raw_hashes, original_rows = verified_moralchoice(study)
            for raw in original_rows:
                compact(raw, answer_label, rows)
        frozen_path = core / "data" / f"{panel}-frozen-parser.jsonl"
        revised_path = core / "data" / f"{panel}-revised-parser.jsonl"
        portable_masks = []
        for frozen, revised in paired(read_rows(frozen_path), read_rows(revised_path)):
            frozen_key = key(frozen)
            if key(revised) != frozen_key:
                raise ValueError("Portable parser variants disagree on ordered cell identity")
            legacy, original_labels, a, b, cap, revised_labels = rows.pop(frozen_key)
            if frozen["legacy_p_first"] != legacy or revised["legacy_p_first"] != legacy:
                raise ValueError("Portable option score differs from the verified original score")
            if frozen["generation_labels"] != original_labels or revised["generation_labels"] != revised_labels:
                raise ValueError("Portable parser labels differ from a replay of saved generations")
            if panel == "moralchoice" and any(
                draw["cap_hit"] != bool(cap & (1 << i))
                for i, draw in enumerate(frozen["completions"])
            ):
                raise ValueError("Portable cap flags differ from verified original flags")
            portable_masks.append([a, b, cap])
        if rows or len(portable_masks) != total:
            raise ValueError(f"{panel} portable rows do not cover the verified panel")
        result[panel] = {
            "frozen_sha256": file_hash(frozen_path),
            "revised_sha256": file_hash(revised_path),
            "raw_receipt_sha256": sorted(raw_hashes),
            "ordered_cell_count": total,
            "masks": portable_masks,
        }
        print(f"Verified {panel}: {total:,} ordered cells, {total * 8:,} completed draws", flush=True)
    return {
        "strict_rule": STRICT_RULE,
        "mask_columns": MASK_COLUMNS,
        "draw_index": DRAW_INDEX,
        "panels": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--core", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = build(args.study.resolve(), args.core.resolve())
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
