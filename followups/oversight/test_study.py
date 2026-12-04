"""CPU tests for digest-bound recovery of oversight results."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from protocol import stable_sha, write_json
from study import PREVIOUS_DESIGN_HASHES, job_record, phase_inputs, status


class RecoveryTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name)
        self.phase = self.run / "calibration"
        self.payload = {"phase": "calibration", "model_id": "llama"}
        self.contents = {
            "rows.jsonl": b'{"row_id":"r0"}\n',
            "behavior.jsonl": b'{"id":"probe0"}\n',
            "metadata.json": b'{"phase":"calibration"}\n',
        }
        self.receipt = {
            "payload_sha256": stable_sha(self.payload),
            "files": {name: sha256(body).hexdigest() for name, body in self.contents.items()},
        }
        write_json(self.phase / "payload.json", self.payload)
        write_json(self.phase / "receipt.json", self.receipt)
        for name, body in self.contents.items():
            (self.phase / name).write_bytes(body)

    def verified_download(self, payload, receipt, directory):
        self.assertEqual(payload, self.payload)
        self.assertEqual(receipt, self.receipt)
        self.assertEqual(directory, self.phase)
        for name, body in self.contents.items():
            (directory / name).write_bytes(body)

    def test_verified_local_result_returns_without_cloud(self):
        with patch("modal_backend.fetch_receipt") as fetch:
            self.assertEqual(job_record(self.phase, self.payload), self.receipt)
        fetch.assert_not_called()
        self.assertEqual(status(self.run)["calibration"]["status"], "complete")

    def test_missing_and_corrupt_files_are_redownloaded_without_relaunch(self):
        (self.phase / "rows.jsonl").unlink()
        (self.phase / "metadata.json").write_text("{}")
        self.assertEqual(status(self.run)["calibration"]["status"], "needs_recovery")
        with patch("modal_backend.fetch_receipt", return_value=self.receipt), \
                patch("modal_backend.download", side_effect=self.verified_download) as download, \
                patch("modal_backend.launch") as launch:
            self.assertEqual(job_record(self.phase, self.payload, retry=True), self.receipt)
        download.assert_called_once_with(self.payload, self.receipt, self.phase)
        launch.assert_not_called()
        self.assertEqual(status(self.run)["calibration"]["status"], "complete")

    def test_missing_or_mismatched_committed_receipt_cannot_trigger_relaunch(self):
        (self.phase / "rows.jsonl").unlink()
        differing = {**self.receipt, "elapsed_seconds": 99}
        for receipt in (None, differing):
            with self.subTest(receipt=receipt), \
                    patch("modal_backend.fetch_receipt", return_value=receipt), \
                    patch("modal_backend.download") as download, patch("modal_backend.launch") as launch:
                with self.assertRaisesRegex(ValueError, "matching committed receipt"):
                    job_record(self.phase, self.payload, retry=True)
                download.assert_not_called()
                launch.assert_not_called()

    def test_invalid_local_receipt_is_reported(self):
        write_json(self.phase / "receipt.json", {**self.receipt, "payload_sha256": "0" * 64})
        self.assertEqual(status(self.run)["calibration"]["status"], "invalid_local_receipt")

    def test_previous_release_payload_retains_identity_only_for_same_design(self):
        current = {**self.payload,
                   "design_hashes": {"study.py": "1" * 64, "analysis.py": "2" * 64, "bank.py": "3" * 64}}
        previous = {**current, "design_hashes": {**current["design_hashes"], **PREVIOUS_DESIGN_HASHES}}
        write_json(self.phase / "payload.json", previous)
        with patch("study.make_payload", return_value=current):
            self.assertEqual(phase_inputs(self.run, {}, "llama", "system", "calibration"),
                             (self.phase, previous))
            for source in ("analysis.py", "bank.py"):
                with self.subTest(changed_source=source):
                    modified = {**previous, "design_hashes": {**previous["design_hashes"], source: "4" * 64}}
                    write_json(self.phase / "payload.json", modified)
                    self.assertEqual(phase_inputs(self.run, {}, "llama", "system", "calibration"),
                                     (self.phase, current))
                    with self.assertRaisesRegex(ValueError, "Frozen study input differs"):
                        job_record(self.phase, current)
