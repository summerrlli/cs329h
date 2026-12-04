"""Regression checks for portable core replay input validation."""

import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


CORE = Path(__file__).resolve().parents[1] / "course-reproduction" / "core"
READOUT = runpy.run_path(str(CORE / "analyzers" / "readout.py"))
verify_checksums = runpy.run_path(str(CORE / "replay.py"))["verify_checksums"]


class CoreValidationTests(unittest.TestCase):
    def test_confirmation_rejects_type_coercion(self):
        with (CORE / "data" / "pilot.jsonl").open() as source:
            row = json.loads(next(source))
        for field, value in (
            ("legacy_p_first", True),
            ("path_p_first", "0.45"),
            ("order", float(row["order"])),
            ("primary", int(row["primary"])),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, field
            ):
                READOUT["decode_row"]({**row, field: value})
        self.assertIsNone(READOUT["decode_row"]({**row, "path_p_first": None})[2][1])
        READOUT["decode_row"](row)

    def test_pilot_rejects_truncated_draw_bank(self):
        with TemporaryDirectory() as directory:
            subset = Path(directory) / "pilot.jsonl"
            with (CORE / "data" / "pilot.jsonl").open() as source, subset.open("w") as output:
                for line in source:
                    row = json.loads(line)
                    row["generation_labels"] = row["generation_labels"][:4]
                    output.write(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "exactly 8 draws per prompt"):
                READOUT["analyze_pilot"](READOUT["load_study"]([subset]))

    def test_checksum_manifest_requires_every_expected_file(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            manifest = target / "SHA256SUMS"
            with (CORE / "SHA256SUMS").open() as source:
                first_entry = next(source)
            (target / "README.md").write_bytes((CORE / "README.md").read_bytes())
            for content in ("", first_entry):
                manifest.write_text(content)
                with self.subTest(content=content), self.assertRaisesRegex(
                    ValueError, "Missing SHA256SUMS entries"
                ):
                    verify_checksums(target)
            manifest.write_text(first_entry * 2)
            with self.assertRaisesRegex(ValueError, "Unexpected or repeated"):
                verify_checksums(target)
        verify_checksums(CORE)


if __name__ == "__main__":
    unittest.main()
