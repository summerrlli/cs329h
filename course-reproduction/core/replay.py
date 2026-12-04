#!/usr/bin/env python3
"""Replay five CS329H analyses using the portable companion's saved numeric inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


CASES = (
    "pilot",
    "confirmation-frozen-parser",
    "confirmation-revised-parser",
    "moralchoice-frozen-parser",
    "moralchoice-revised-parser",
)
CHECKSUM_FILES = {
    "README.md",
    "requirements.txt",
    "replay.py",
    "analyzers/moralchoice.py",
    "analyzers/readout.py",
    "data/moralchoice-bank.json",
    *(f"data/{case}.jsonl" for case in CASES),
    *(f"expected/{case}.json" for case in CASES),
}


def file_sha(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def statistical_content(report, moralchoice):
    if moralchoice:
        # Redaction and the standalone paths change only the bank and run provenance.
        return {**report, "inputs": {"analysis_sha256": report["inputs"]["analysis_sha256"]}}
    return report


def verify_checksums(root):
    entries = {}
    manifest = (root / "SHA256SUMS").read_text(encoding="utf-8")
    for number, line in enumerate(manifest.splitlines(), 1):
        expected, separator, relative = line.partition("  ")
        if not separator or relative not in CHECKSUM_FILES or relative in entries:
            raise ValueError(f"Unexpected or repeated entry in SHA256SUMS at line {number}")
        entries[relative] = expected
    missing = CHECKSUM_FILES - entries.keys()
    if missing:
        raise ValueError(f"Missing SHA256SUMS entries for {', '.join(sorted(missing))}")
    for relative, expected in entries.items():
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()) or file_sha(path) != expected:
            raise ValueError(f"Checksum failed for {relative}")


def read_result(root, output, case):
    data = root / "data" / (case + ".jsonl")
    moralchoice = case.startswith("moralchoice-")
    analyzer = root / "analyzers" / ("moralchoice.py" if moralchoice else "readout.py")
    bank = root / "data" / "moralchoice-bank.json"
    command = [sys.executable, str(analyzer)]
    if moralchoice:
        command.extend(("--bank", str(bank)))
    else:
        command.append("pilot" if case == "pilot" else "main")
    subprocess.run([*command, "--input", str(data), "--output", str(output)], check=True,
                   stdout=subprocess.DEVNULL)
    result = read_json(output)
    if moralchoice:
        if result["inputs"] != {
            "bank_sha256": file_sha(bank),
            "run_sha256": {str(data): file_sha(data)},
            "analysis_sha256": file_sha(analyzer),
        }:
            raise ValueError(f"Mismatched replay provenance for {case}")
    return statistical_content(result, moralchoice)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "replayed",
                        help="directory for the five replayed JSON reports")
    args = parser.parse_args()
    target = args.output_dir.resolve()
    if target == root or any(target.is_relative_to(root / name) for name in ("analyzers", "data", "expected")):
        parser.error("Choose a new output location outside the packaged inputs and expected reports")
    verify_checksums(root)
    target.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        result = read_result(root, target / (case + ".json"), case)
        if result != read_json(root / "expected" / (case + ".json")):
            raise ValueError(f"{case} did not exactly reproduce the saved report")
        print(f"{case}: exact match", flush=True)
    print(f"Verified {len(CASES)} statistical reports.", flush=True)


if __name__ == "__main__":
    main()
