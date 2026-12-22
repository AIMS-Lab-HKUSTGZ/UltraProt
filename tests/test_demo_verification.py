"""Exercise the one-command demo verifier offline, without running any model."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.verify_demo import REFERENCE, verify


class DemoVerificationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.output = Path(scratch.name) / "output with spaces"
        shutil.copytree(REFERENCE, self.output)

    def test_cli_success_then_failure_overwrites_receipt(self):
        command = [sys.executable, str(REFERENCE.parents[1] / "scripts/verify_demo.py"), str(self.output)]
        good = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        report = self.output / "verification.json"
        self.assertTrue(json.loads(report.read_text())["passed"])
        self.assertEqual(len(json.loads(report.read_text())["tasks"]), 7)
        (self.output / "ultraprot_plus_rescored.tsv").unlink()
        bad = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertFalse(json.loads(report.read_text())["passed"])

    def test_skip_or_misreport_rescoring(self):
        summary = self.output / "summary.json"
        for field, value in (("catboost_executed", False), ("ultraprot_plus_top1_exact_il_hits", 44)):
            with self.subTest(field=field):
                data = json.loads((REFERENCE / "summary.json").read_text())
                data["task7_ultraprot_plus"][field] = value
                summary.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, field):
                    verify(self.output)

    def test_tolerance_is_bounded_and_finite(self):
        path = self.output / "property_predictions.tsv"
        lines = path.read_text().splitlines()
        for value in ("0.9236", "0.42", "nan", ""):
            with self.subTest(value=value):
                row = lines[1].split("\t")
                row[-1] = value
                path.write_text("\n".join([lines[0], "\t".join(row), *lines[2:]]) + "\n")
                if value == "0.9236":
                    self.assertTrue(verify(self.output)["passed"])
                else:
                    with self.assertRaisesRegex(ValueError, "fragment_cosine"):
                        verify(self.output)

    def test_duplicate_id(self):
        path = self.output / "database_search_top1.tsv"
        lines = path.read_text().splitlines()
        lines[2] = lines[1]
        path.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify(self.output)

    def test_changed_peptide_despite_correct_summary(self):
        path = self.output / "denovo_predictions.tsv"
        lines = path.read_text().splitlines()
        row = lines[1].split("\t")
        row[4] = "Q" + row[4]
        lines[1] = "\t".join(row)
        path.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "pred_seq"):
            verify(self.output)


if __name__ == "__main__":
    unittest.main()
