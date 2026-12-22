"""Lightweight unit tests for benchmarks/scripts/reproduce.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPRODUCE_PATH = REPO_ROOT / "benchmarks" / "scripts" / "reproduce.py"


def load_reproduce_module():
    spec = importlib.util.spec_from_file_location("benchmarks_reproduce", REPRODUCE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class BenchmarkReproduceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_reproduce_module()

    def test_parse_numpy_version_supports_v1_and_v2(self):
        self.assertEqual(self.mod.parse_numpy_version("1.26.4"), (1, 26, 4))
        self.assertEqual(self.mod.parse_numpy_version("2.4.6"), (2, 4, 6))
        self.assertEqual(self.mod.parse_numpy_version("2.1.0rc1"), (2, 1, 0))
        self.assertIsNone(self.mod.parse_numpy_version("invalid"))

    def test_normalize_panels_and_skip_pymol(self):
        all_no_pymol = self.mod.normalize_panels(None, skip_pymol=True)
        self.assertEqual(len(all_no_pymol), 22)
        self.assertNotIn("4e", all_no_pymol)

        subset = self.mod.normalize_panels(["Fig5e", "2ab"], skip_pymol=False)
        self.assertEqual(subset, ["2ab", "5e"])

        with self.assertRaises(SystemExit):
            self.mod.normalize_panels(["Fig9z"], skip_pymol=False)

    def test_verify_fig4e_inputs_checksums_and_atoms(self):
        self.assertEqual(self.mod.verify_fig4e_inputs(), 3)

    def test_all_panel_scripts_exist(self):
        scripts_dir = REPO_ROOT / "benchmarks" / "scripts"
        for panel in self.mod.PANELS:
            self.assertTrue((scripts_dir / f"Fig{panel}.py").is_file(), panel)

    def test_skip_pymol_subset_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = self.mod.main(["--output", tmp, "--only", "Fig5d", "--skip-pymol"])
            self.assertEqual(rc, 0)
            runs = list(Path(tmp).glob("run_*"))
            self.assertEqual(len(runs), 1)
            self.assertTrue((runs[0] / "Fig5" / "5d.csv").is_file())


if __name__ == "__main__":
    unittest.main()
