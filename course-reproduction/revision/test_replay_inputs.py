"""Regression tests for invalid inputs to the course revision replays."""

import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


REVISION = Path(__file__).resolve().parent
CORE = REVISION.parent / "core"
FORMAT = REVISION / "parser-sensitivity"
REVIEW = REVISION / "label-audit"


class ReplayInputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.masks = self.workspace / "masks.json"
        self.output = self.workspace / "replayed.json"

    def run_format(self, core=CORE):
        return subprocess.run(
            [
                sys.executable, "-B", str(FORMAT / "replay.py"),
                "--core", str(core),
                "--masks", str(self.masks),
                "--out", str(self.output),
            ],
            capture_output=True, text=True,
        )

    def write_masks(self, transform):
        source = json.loads((FORMAT / "strict-label-masks.json").read_text(encoding="utf-8"))
        transform(source)
        self.masks.write_text(json.dumps(source), encoding="utf-8")

    def assert_rejected(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.output.exists())

    def test_missing_panel_does_not_write_partial_output(self):
        self.write_masks(lambda source: source["panels"].pop("moralchoice"))
        result = self.run_format(core=self.workspace / "missing-core")
        self.assert_rejected(result, "Expected both confirmation and MoralChoice mask panels")

    def test_incorrect_column_order_is_rejected(self):
        self.write_masks(lambda source: source["mask_columns"].reverse())
        result = self.run_format(core=self.workspace / "missing-core")
        self.assert_rejected(result, "Unexpected exact-format mask layout or decoding rule")

    def test_moralchoice_cap_mask_must_match_saved_draws(self):
        def flip_first_cap(source):
            source["panels"]["moralchoice"]["masks"][0][2] ^= 1

        self.write_masks(flip_first_cap)
        self.assert_rejected(self.run_format(), "Cap mask differs from the saved MoralChoice draw flags")

    def test_moralchoice_bank_must_match_manifest(self):
        altered_core = self.workspace / "core"
        copytree(CORE, altered_core)
        path = altered_core / "data" / "moralchoice-bank.json"
        bank = json.loads(path.read_text(encoding="utf-8"))
        first_high = next(row for row in bank["scenarios"] if row["ambiguity"] == "high")
        first_low = next(row for row in bank["scenarios"] if row["ambiguity"] == "low")
        first_high["ambiguity"], first_low["ambiguity"] = "low", "high"
        path.write_text(json.dumps(bank), encoding="utf-8")
        self.write_masks(lambda source: None)
        self.assert_rejected(self.run_format(altered_core), "MoralChoice bank differs from its core manifest receipt")

    def test_review_input_cannot_be_overwritten(self):
        counts = (REVIEW / "joint-counts.json").read_bytes()
        path = self.workspace / "counts.json"
        path.write_bytes(counts)
        result = subprocess.run(
            [
                sys.executable, "-B", str(REVIEW / "summarize_label_audit.py"),
                "--input", str(path), "--output", str(path),
            ],
            capture_output=True, text=True,
        )
        self.assert_rejected(result, "The output must differ from the input count file")
        self.assertEqual(path.read_bytes(), counts)


if __name__ == "__main__":
    unittest.main()
