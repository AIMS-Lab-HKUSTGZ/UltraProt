"""Regression checks for custom MGF inference without model weights or a GPU."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from pytorch_lightning import LightningModule

from src.datasets.mgf_dataset import MGFDataset
from src.main.inference.denovo.denovo import DenovoInferenceModule
from src.utils.constants import AA_TO_IDX, IDX_TO_AA
from src.utils.denovo_metrics import PeptideMetricsCalculator


class CustomMGFTests(unittest.TestCase):
    def test_title_identifies_spectrum_but_only_seq_supplies_label(self):
        dataset = MGFDataset.__new__(MGFDataset)
        for title, seq in [("scan 42", None), ("PEPTIDE/2", None),
                           ("PEPTIDE", None), ("scan 42", "PEPTIDE")]:
            with self.subTest(title=title, seq=seq):
                params = {"title": title, "pepmass": (500.0,), "charge": [2]}
                if seq is not None:
                    params["seq"] = seq
                spectrum = {"params": params, "m/z array": np.array([125.0]),
                            "intensity array": np.array([10.0])}
                row = dataset._process_mgf_spectrum(spectrum, "sample", 1)
                self.assertEqual(row["modified_sequence"], seq or "")
                self.assertIn(title, row["experiment_name"])

    def test_decode_skips_control_tokens_and_stops_at_eos_or_pad(self):
        metrics = PeptideMetricsCalculator(IDX_TO_AA)
        for stop in ("[EOS]", "[PAD]"):
            with self.subTest(stop=stop):
                symbols = ["[DEC]", "A", "[CLS]", "[MASK]", "[ENC]", "M(ox)", stop, "K"]
                tokens = torch.tensor([AA_TO_IDX[s] for s in symbols])
                self.assertEqual(metrics._token_to_aa(tokens), ["A", "M(ox)"])

    def test_neutral_mass_conversion_before_device_transfer(self):
        module = DenovoInferenceModule.__new__(DenovoInferenceModule)
        for target, dtype in (("mps", torch.float32), ("cpu", torch.float64)):
            with self.subTest(target=target), patch.object(
                LightningModule, "transfer_batch_to_device"
            ) as transfer:
                batch = {"neutral_mass": torch.tensor([998.25], dtype=torch.float64)}
                module.transfer_batch_to_device(batch, torch.device(target), 0)
                transfer.assert_called_once()
                mass = transfer.call_args.args[0]["neutral_mass"]
                self.assertEqual(mass.dtype, dtype)
                self.assertEqual(mass.item(), 998.25)
                self.assertEqual(batch["neutral_mass"].dtype, torch.float64)
