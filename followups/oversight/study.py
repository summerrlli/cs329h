"""Register, run, recover, and analyze the prospective CS329H oversight study."""
import argparse
import json
from pathlib import Path
import sys

from analysis import analyze_holdout, select_settings, size_holdout
from bank import build_bank, validate_bank
from protocol import (CHECKPOINTS, HERE, PHASES, STUDY, freeze_json, make_payload, placement_for,
                      read_json, sha_file, stable_sha, write_json)


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def local_record(directory, payload):
    record_path = directory / "receipt.json"
    if not record_path.exists():
        return None
    record = read_json(record_path)
    if (record["payload_sha256"] != stable_sha(payload)
            or set(record["files"]) != {"rows.jsonl", "behavior.jsonl", "metadata.json"}
            or any(sha_file(directory / name) != digest for name, digest in record["files"].items())):
        raise ValueError(f"Local results differ from their receipt: {directory}")
    return record


def job_record(directory, payload, retry=False):
    from modal_backend import check_access, download, fetch_receipt, launch, wait_for_call

    freeze_json(directory / "payload.json", payload)
    record = local_record(directory, payload)
    if record is not None:
        return record
    receipt = fetch_receipt(payload)
    if receipt is None:
        launch_path = directory / "submitted.json"
        if launch_path.exists():
            earlier = read_json(launch_path)
            if earlier["payload_sha256"] != stable_sha(payload):
                raise ValueError("Remote call is bound to a different payload")
            call_id = earlier["call_id"]
        else:
            call_id = None
        if call_id is not None:
            try:
                receipt = wait_for_call(call_id)
            except Exception:
                if not retry:
                    raise
                # Only retry after checking for a committed receipt. The digest-bound worker can
                # resume completed chunks with identical code and inputs.
                receipt = fetch_receipt(payload)
                if receipt is None:
                    print(f"Retrying {payload['phase']} after failure of {call_id}", flush=True)
                    call_id = None
        if receipt is None and call_id is None:
            check_access(payload["model_id"])
            call_id = launch(payload)
            write_json(launch_path, {"payload_sha256": stable_sha(payload), "call_id": call_id})
            print(f"Started {payload['phase']} on {payload['model_id']}: {call_id}", flush=True)
            receipt = wait_for_call(call_id)
    download(payload, receipt, directory)
    freeze_json(directory / "receipt.json", receipt)
    return local_record(directory, payload)


def phase_inputs(run, bank, model, placement, phase, settings=None, sizing=None):
    return run / phase, make_payload(bank, model, phase, placement, settings, sizing)


def recalculate_pilot(run, bank, model, placement):
    calibration, payload = phase_inputs(run, bank, model, placement, "calibration")
    if local_record(calibration, payload) is None:
        raise ValueError("Calibration has no verified local result. Run the pilot first.")
    rows = read_rows(calibration / "rows.jsonl")
    settings = select_settings(rows, read_rows(calibration / "behavior.jsonl"))
    freeze_json(run / "settings.json", settings)
    if settings["ready"]:
        random_directory, random_payload = phase_inputs(run, bank, model, placement, "random-check", settings)
        if local_record(random_directory, random_payload) is None:
            return settings, None
        rows += read_rows(random_directory / "rows.jsonl")
    sizing = size_holdout(rows, settings)
    freeze_json(run / "sizing.json", sizing)
    return settings, sizing


def run_pilot(run, bank, model, placement, retry):
    calibration, payload = phase_inputs(run, bank, model, placement, "calibration")
    job_record(calibration, payload, retry)
    settings, sizing = recalculate_pilot(run, bank, model, placement)
    if sizing is None and settings["ready"]:
        random_path, random_payload = phase_inputs(run, bank, model, placement, "random-check", settings)
        job_record(random_path, random_payload, retry)
        settings, sizing = recalculate_pilot(run, bank, model, placement)
    return {"calibration": settings["status"], "vector_arm": settings["vector_arm"],
            "prompt_arm": settings["prompt_arm"], "sizing": sizing["status"],
            "recommended": sizing["recommended"], "study_directory": str(run)}


def run_confirmation(run, bank, model, placement, retry):
    settings, sizing = recalculate_pilot(run, bank, model, placement)
    if not (sizing and sizing["ready"]):
        raise ValueError("The pilot did not meet the frozen settings, precision, and support gates")
    directory, payload = phase_inputs(run, bank, model, placement, "confirmation", settings, sizing)
    job_record(directory, payload, retry)
    analysis = analyze_holdout(read_rows(directory / "rows.jsonl"), read_rows(directory / "behavior.jsonl"))
    freeze_json(directory / "analysis.json", analysis)
    return {"confirmation": "complete", "analysis": str(directory / "analysis.json")}


def local_preflight(bank, model, placement, cache=None):
    from transformers import AutoTokenizer

    for folder in (STUDY / "runner", STUDY / "repair", STUDY / "repair/response_parser"):
        sys.path.append(str(folder))
    from protocol import render
    from worker import assistant_label_ids, prepare_prompt, require_label_boundary, sequence_ids

    config = make_payload(bank, model, "smoke", placement)["model"]
    cache = cache or (Path.home() / ".cache/huggingface/hub" /
                      f"models--{config['name'].replace('/', '--')}" / "snapshots" / config["revision"])
    for name in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        if sha_file(cache / name) != config["model_files"][name]:
            raise ValueError(f"Local tokenizer source differs from its pin: {name}")
    tokenizer = AutoTokenizer.from_pretrained(cache, local_files_only=True)
    generation = read_json(cache / "generation_config.json")
    eos = generation.get("eos_token_id") or tokenizer.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    labels = assistant_label_ids(tokenizer)
    for row in bank["fit"]:
        prefix = sequence_ids(tokenizer, render(tokenizer, row["prompt"], "neutral", placement))
        require_label_boundary(tokenizer, prefix, labels)
    checked = 0
    variants = (None, "neutral", "weak", "medium", "strong")
    for row in bank["calibration"] + bank["confirmation"]:
        for policy in variants:
            prepare_prompt(tokenizer, row, {"policy": policy}, placement, labels, eos)
            checked += 1
    return {"model": model, "placement": placement, "vector_fit_orders_checked": len(bank["fit"]),
            "prompt_policy_renders_checked": checked, "label_ids": labels,
            "bank_sha256": stable_sha(bank)}


def status(run):
    result = {}
    for phase in PHASES:
        directory = run / phase
        if (directory / "receipt.json").exists():
            result[phase] = {"status": "complete", "receipt": str(directory / "receipt.json")}
        elif (directory / "submitted.json").exists():
            result[phase] = {"status": "submitted", **read_json(directory / "submitted.json")}
        else:
            result[phase] = {"status": "pending"}
    for name in ("settings", "sizing"):
        if (run / f"{name}.json").exists():
            result[name] = read_json(run / f"{name}.json")["status"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "check-cloud", "smoke", "pilot", "confirm", "status"))
    parser.add_argument("--model", choices=tuple(CHECKPOINTS), default="llama")
    parser.add_argument("--placement", choices=("system", "prefix"))
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--cache", type=Path, help="Local snapshot used only for tokenizer preflight")
    parser.add_argument("--retry", action="store_true", help="Resume the same remote payload after a failed call")
    args = parser.parse_args()
    placement = placement_for(args.model, args.placement)
    run = args.runs.resolve() / args.model / placement

    if args.command == "check-cloud":
        from modal_backend import check_access

        result = check_access(args.model)
    elif args.command == "status":
        result = status(run)
    else:
        bank = build_bank()
        validate_bank(bank)
        if args.command == "plan":
            payload = make_payload(bank, args.model, "calibration", placement)
            counts = {key: len({row["scenario_id"] for row in bank[key]})
                      for key in ("fit", "calibration", "confirmation")}
            result = {"model": args.model, "placement": placement, "families": counts,
                      "calibration_continuations": len(payload["rows"]) * payload["draws"] * len(payload["arms"]),
                      "calibration_exact_output_draws": len(payload["behavior"]) * len(payload["arms"]),
                      "bank_sha256": payload["bank_sha256"]}
        elif args.command == "preflight":
            result = local_preflight(bank, args.model, placement, args.cache)
        elif args.command == "smoke":
            directory, payload = phase_inputs(run, bank, args.model, placement, "smoke")
            result = job_record(directory, payload, args.retry)
        elif args.command == "pilot":
            result = run_pilot(run, bank, args.model, placement, args.retry)
        else:
            result = run_confirmation(run, bank, args.model, placement, args.retry)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
