"""Regression tests for custom-data entry points, database build/search, simulation, UltraProt+, and training helpers."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


class CustomEntrypointTests(unittest.TestCase):
    def test_rt_dataset_never_copies_raw_minutes_into_irt_normalized(self):
        from src.datasets.rt_ccs_dataset import RTDataset
        from src.inference.property_prediction.utils.results import (
            calculate_mse_from_csv,
            save_results_to_csv,
        )

        with TemporaryDirectory() as td:
            in_csv = Path(td) / "raw_minutes.csv"
            pd.DataFrame(
                {
                    "sequence": ["LHNHYTQK", "VSHEDPEVK", "GPSVFPLAPSSK"],
                    "retention_time": [12.77, 19.34, 24.51],
                }
            ).to_csv(in_csv, index=False)

            ds = RTDataset(str(in_csv))
            item0 = ds[0]
            self.assertAlmostEqual(float(item0["retention_time"]), 12.77, places=2)
            self.assertTrue(pd.isna(float(item0["irt"])))
            self.assertTrue(pd.isna(float(item0["irt_normalized"])))

            out_csv = Path(td) / "pred.csv"
            save_results_to_csv(
                [
                    {"peptide": "LHNHYTQK", "rt_pred_normalized": -0.5, "rt_true_normalized": None, "irt_pred": 34.1, "rt_pred": None, "rt_true": 12.77},
                    {"peptide": "VSHEDPEVK", "rt_pred_normalized": 0.1, "rt_true_normalized": None, "irt_pred": 60.3, "rt_pred": None, "rt_true": 19.34},
                    {"peptide": "GPSVFPLAPSSK", "rt_pred_normalized": 0.7, "rt_true_normalized": None, "irt_pred": 86.5, "rt_pred": None, "rt_true": 24.51},
                ],
                out_csv,
                task="rt",
            )
            metrics = calculate_mse_from_csv(out_csv, task="rt")
            self.assertEqual(metrics["eval_space"], "uncalibrated")
            self.assertIsNone(metrics["MAE_RT"])
            self.assertIsNone(metrics["R²_RT"])
            self.assertGreater(metrics["pearson_r_irt_vs_rt"], 0.99)

            cal_csv = Path(td) / "pred_calibrated.csv"
            save_results_to_csv(
                [
                    {"peptide": "LHNHYTQK", "rt_pred_normalized": -0.5, "rt_true_normalized": None, "irt_pred": 34.1, "rt_pred": 13.0, "rt_true": 12.77},
                    {"peptide": "VSHEDPEVK", "rt_pred_normalized": 0.1, "rt_true_normalized": None, "irt_pred": 60.3, "rt_pred": 19.1, "rt_true": 19.34},
                ],
                cal_csv,
                task="rt",
            )
            cal_metrics = calculate_mse_from_csv(cal_csv, task="rt")
            self.assertEqual(cal_metrics["eval_space"], "calibrated_rt")
            self.assertEqual(cal_metrics["unit"], "min")
            self.assertAlmostEqual(cal_metrics["MAE_RT"], 0.235, places=3)

            norm_csv = Path(td) / "pred_norm.csv"
            save_results_to_csv(
                [
                    {"peptide": "LHNHYTQK", "rt_pred_normalized": -0.5, "rt_true_normalized": -0.4, "irt_pred": 34.1, "rt_pred": None, "rt_true": 12.77},
                    {"peptide": "VSHEDPEVK", "rt_pred_normalized": 0.1, "rt_true_normalized": 0.2, "irt_pred": 60.3, "rt_pred": None, "rt_true": 19.34},
                ],
                norm_csv,
                task="rt",
            )
            norm_metrics = calculate_mse_from_csv(norm_csv, task="rt")
            self.assertEqual(norm_metrics["eval_space"], "normalized_irt")
            self.assertAlmostEqual(norm_metrics["MAE_RT"], 0.1, places=5)

    def test_ccs_dataset_supports_unlabeled_and_separates_raw_from_scaled(self):
        from src.datasets.rt_ccs_dataset import CCSDataset

        with TemporaryDirectory() as td:
            nolab_csv = Path(td) / "ccs_nolab.csv"
            pd.DataFrame({"sequence": ["LHNHYTQK"], "charge": [2]}).to_csv(nolab_csv, index=False)
            ds_nolab = CCSDataset(str(nolab_csv))
            item = ds_nolab[0]
            self.assertEqual(int(item["charge"]), 2)
            self.assertTrue(pd.isna(float(item["ccs"])))
            self.assertTrue(pd.isna(float(item["ccs_normalized"])))

            raw_csv = Path(td) / "ccs_raw.csv"
            pd.DataFrame({"sequence": ["LHNHYTQK"], "charge": [2], "ccs": [330.5]}).to_csv(raw_csv, index=False)
            ds_raw = CCSDataset(str(raw_csv))
            item_raw = ds_raw[0]
            self.assertAlmostEqual(float(item_raw["ccs"]), 330.5, places=2)
            self.assertTrue(pd.isna(float(item_raw["ccs_normalized"])))

    def test_mzml_missing_psims_raises_clear_import_error(self):
        import importlib.util
        from src.datasets.mgf_dataset import MGFDataset

        if importlib.util.find_spec("psims") is not None:
            self.skipTest("psims is installed in this environment")

        with TemporaryDirectory() as td:
            mzml_path = Path(td) / "sample.mzML"
            mzml_path.write_text(
                '<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml"></mzML>',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ImportError, "psims"):
                MGFDataset(data_paths=[str(mzml_path)])

    def test_build_database_config_does_not_require_faiss_by_default(self):
        cfg_path = REPO_ROOT / "src/configs/datasets/retrieval_build_database.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertFalse(cfg.get("use_faiss"))

    def test_database_searcher_loads_fp32_npy_memmap_and_uses_tdc_plus_one(self):
        import pickle
        from src.inference.database_search.database_searcher import DatabaseSearcher

        with TemporaryDirectory() as td:
            db_dir = Path(td)
            arr = np.arange(3 * 512, dtype=np.float32).reshape(3, 512)
            mm = np.lib.format.open_memmap(db_dir / "embeddings.npy", mode="w+", dtype=np.float32, shape=arr.shape)
            mm[:] = arr
            mm.flush()
            del mm
            np.save(db_dir / "masses.npy", np.array([800.0, 900.0, 1000.0], dtype=np.float32))
            with open(db_dir / "metadata.pkl", "wb") as f:
                pickle.dump(
                    {
                        "peptides": ["PEPTIDEA", "PEPTIDEB", "PEPTIDEC"],
                        "decoys": [False, False, True],
                        "masses": [800.0, 900.0, 1000.0],
                        "embedding_dim": 512,
                        "embedding_dtype": "float32",
                    },
                    f,
                )
            searcher = DatabaseSearcher(database_dir=db_dir, use_gpu=False)
            self.assertEqual(searcher.embeddings.shape, (3, 512))
            self.assertEqual(searcher.embeddings.dtype, np.float32)
            np.testing.assert_array_equal(np.asarray(searcher.embeddings), arr)

            # 10 pure-target rank-1 hits -> min q = (0 + 1) / 10 = 0.1, so 0 pass 1% FDR and 10 pass 10% FDR
            hits = [
                {
                    "rank": 0,
                    "score": 1.0 - 0.01 * i,
                    "predicted_peptide": f"PEPTIDE{i}",
                    "spectrum_peptide": f"PEPTIDE{i}",
                    "decoy": False,
                    "file": "f1",
                    "spectrum_file_index": i,
                }
                for i in range(10)
            ]
            self.assertEqual(len(searcher.apply_fdr(hits, 0.01)), 0)
            self.assertEqual(len(searcher.apply_fdr(hits, 0.10)), 10)

    def test_peptide_dataset_decoy_headers_order_invariance_and_no_double_ox(self):
        from src.datasets.peptide_dataset import PeptideDataset

        with TemporaryDirectory() as td:
            # 1. Explicit DECOY headers preserved without regenerating decoys of decoys, no M(ox)(ox)
            mixed = Path(td) / "mixed.fasta"
            mixed.write_text(
                ">TARGET_1\nVM(ox)HEALHNHYTQK\n>DECOY_1\nKQTYHNHLAEHM(ox)V\n",
                encoding="utf-8",
            )
            ds_mixed = PeptideDataset([str(mixed)], show_progress=False, ptm={"enabled": True, "acetyl": False, "oxidation": True})
            peps = [r.peptide for r in ds_mixed.records]
            self.assertFalse(any("(ox)(ox)" in p for p in peps))
            by_pep = {r.peptide: r.is_decoy for r in ds_mixed.records}
            self.assertFalse(by_pep["VM(ox)HEALHNHYTQK"])
            self.assertTrue(by_pep["KQTYHNHLAEHM(ox)V"])

            # 2. Pure-target FASTA with mutually reversed targets is line-order invariant
            f1 = Path(td) / "order1.fasta"
            f2 = Path(td) / "order2.fasta"
            f1.write_text(">T1\nACDEFGHK\n>T2\nKHGFEDCA\n", encoding="utf-8")
            f2.write_text(">T2\nKHGFEDCA\n>T1\nACDEFGHK\n", encoding="utf-8")
            ds1 = PeptideDataset([str(f1)], show_progress=False, ptm={"enabled": False})
            ds2 = PeptideDataset([str(f2)], show_progress=False, ptm={"enabled": False})
            self.assertEqual([(r.peptide, r.is_decoy) for r in ds1.records], [(r.peptide, r.is_decoy) for r in ds2.records])
            self.assertTrue(all(not r.is_decoy for r in ds1.records))

    def test_simulation_backbone_peaks_support_bare_c_proforma_and_standard_charge(self):
        import io
        from src.inference.spectrum_simulation.simulation import (
            intensity_predictions_to_theoretical_peaks,
            write_mgf_spectrum,
        )

        peps = ["TPEVTCVVVDVSHED", "VM[Oxidation]HEALHNHYTQK", "LHNHYTQK"]
        charges = [2, 3, 2]
        preds = torch.full((3, 882), 0.5, dtype=torch.float32)
        peaks = intensity_predictions_to_theoretical_peaks(
            preds, peps, charges, max_len=50, max_by_charge=3, neutral_loss_types=["H2O", "NH3"], threshold=0.01
        )
        for p, (mz, inten) in zip(peps, peaks):
            self.assertGreater(len(mz), 0, f"Expected non-zero peaks for {p}")
            self.assertTrue(np.all((mz >= 50.0) & (mz <= 2500.0)))
        # LHNHYTQK (len 8, charge 2+) has at most 2 * 7 * 2 = 28 backbone b/y peaks (never 103!)
        self.assertLessEqual(len(peaks[2][0]), 28)

        buf = io.StringIO()
        write_mgf_spectrum(buf, "LHNHYTQK", 520.767, 2, "HCD", peaks[2][0], peaks[2][1], "s1")
        self.assertIn("CHARGE=2+\n", buf.getvalue())
        self.assertNotIn("CHARGE=+2", buf.getvalue())

        # B3: numeric ProForma mass shifts match named modifications, invalid strings still rejected
        from src.inference.spectrum_simulation.simulation import compute_backbone_by_coordinates

        np.testing.assert_allclose(
            compute_backbone_by_coordinates("M[+15.994915]K"),
            compute_backbone_by_coordinates("M(ox)K"),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            compute_backbone_by_coordinates("C[+57.021464]K"),
            compute_backbone_by_coordinates("C(carbamidomethyl)K"),
            atol=1e-5,
        )
        with self.assertRaises(ValueError):
            compute_backbone_by_coordinates("M[Foo]K")

    def test_base_dataset_preserves_original_indices_for_unsorted_peaks(self):
        from src.datasets.base_dataset import BaseMassSpecDataset

        ds = BaseMassSpecDataset(n_peaks=10, min_mz=50.0, max_mz=2500.0, min_intensity=0.01, remove_precursor_tol=2.0)
        mz = torch.tensor([300.0, 100.0, 200.0])
        inten = torch.tensor([1.0, 0.5, 0.8])
        labels = [3, 1, 2]
        spec, orig_idx = ds._process_peaks(mz, inten, 500.0, 2)
        mapped = [labels[int(i)] for i in orig_idx]
        # After sorting peaks to [100, 200, 300], original labels must align to [1, 2, 3]
        self.assertEqual(mapped, [1, 2, 3])
        self.assertAlmostEqual(float(spec[0, 0]), 100.0, places=3)

    def test_ultraprot_plus_validates_features_run_col_and_composite_spectrum_key(self):
        from src.inference.ultraprot_plus.rescoring import rescore_runs, select_top_psm_per_spectrum
        from src.inference.ultraprot_plus.schema import COMMON_FEATURES

        # Partial 2-column table rejected loudly
        partial = pd.DataFrame({"source_run": ["r1"], "spectrum_id": ["s1"], "native_score": [1.0], "tf_mean_logp": [-0.5]})
        with self.assertRaisesRegex(ValueError, "Missing required evidence feature columns"):
            rescore_runs(partial)

        # Missing source_run rejected unless allow_single_run_fallback=True
        full_no_run = pd.DataFrame({f: [1.0] for f in COMMON_FEATURES})
        full_no_run["spectrum_id"] = ["s1"]
        with self.assertRaisesRegex(ValueError, "Missing run column"):
            rescore_runs(full_no_run)

        # Two runs sharing spectrum_id='s1' must keep 2 winners, not collapse to 1
        two_runs = pd.DataFrame(
            {
                "source_run": ["runA", "runA", "runB", "runB"],
                "spectrum_id": ["s1", "s1", "s1", "s1"],
                "score": [0.9, 0.5, 0.8, 0.4],
                "is_decoy": [False, True, False, True],
            }
        )
        winners = select_top_psm_per_spectrum(two_runs, "score")
        self.assertEqual(len(winners), 2)
        self.assertEqual(set(winners["source_run"]), {"runA", "runB"})

        # B2: identity-blind table (no is_decoy) works with decoy_col=None and gives clear ValueError otherwise
        blind = two_runs.drop(columns=["is_decoy"])
        with self.assertRaisesRegex(ValueError, "identity-blind"):
            select_top_psm_per_spectrum(blind, "score")
        blind_winners = select_top_psm_per_spectrum(blind, "score", decoy_col=None)
        self.assertEqual(len(blind_winners), 2)

    def test_property_finetune_validation_computes_exact_global_mse_and_r2(self):
        from src.train.property_finetune import PropertyTrainModule

        class IdentityModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.preds = [
                    torch.tensor([0.0, 1.0, 2.0, 3.0]),
                    torch.tensor([5.0, 6.0]),
                ]
                self.i = 0

            def forward(self, peptide_token, peptide_mask, charge=None):
                out = self.preds[self.i]
                self.i += 1
                return {"property_pred": out}

        mod = PropertyTrainModule(model=IdentityModel(), task="rt")
        logged = {}
        mod.log = lambda k, v, **kw: logged.__setitem__(k, float(v))
        mod.validation_step({"peptide_token": torch.zeros(4, 2), "peptide_mask": torch.ones(4, 2), "irt_normalized": torch.tensor([0.0, 1.0, 2.0, 3.0])}, 0)
        mod.validation_step({"peptide_token": torch.zeros(2, 2), "peptide_mask": torch.ones(2, 2), "irt_normalized": torch.tensor([4.0, 5.0])}, 1)
        mod.on_validation_epoch_end()
        # Global MSE = 2/6 = 0.3333..., Global R^2 = 1 - 2/17.5 = 0.885714...
        self.assertAlmostEqual(logged["val/loss"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(logged["val/r2"], 1.0 - 2.0 / 17.5, places=4)


if __name__ == "__main__":
    unittest.main()
