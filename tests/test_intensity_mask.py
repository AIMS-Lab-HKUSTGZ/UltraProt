"""Regression tests for the Configuration II fragment-intensity objective."""

import math
import unittest

import numpy as np
import torch

from src.datasets.simulation_theoretical_dataset import SpectrumSimulationTheoreticalDataset
from src.utils.losses import spectral_contrast_loss


class IntensityMaskTests(unittest.TestCase):
    def test_masked_predictions_do_not_change_loss_or_gradients(self):
        labels = torch.tensor([[1.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, False]])
        gradients = []
        for value in (0.0, 100.0):
            pred = torch.tensor([[1.0, 1.0, value]], dtype=torch.bfloat16, requires_grad=True)
            loss = spectral_contrast_loss(pred, labels, valid_ion_mask=mask)
            self.assertEqual(loss.dtype, torch.float32)
            # The second ion is eligible even though its measured intensity is zero.
            self.assertAlmostEqual(loss.item(), 0.5, places=6)
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
            self.assertGreater(pred.grad[0, 1].item(), 0.0)
            self.assertEqual(pred.grad[0, 2].item(), 0.0)
            gradients.append(pred.grad)
        torch.testing.assert_close(*gradients)

    def test_zero_target_is_excluded_but_zero_prediction_is_scored(self):
        pred = torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0]], requires_grad=True)
        labels = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
        mask = torch.ones_like(labels, dtype=torch.bool)
        loss = spectral_contrast_loss(pred, labels, valid_ion_mask=mask)
        self.assertAlmostEqual(loss.item(), (0.5 + 1.0) / 2, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        torch.testing.assert_close(pred.grad[2], torch.zeros(2))

    def test_perfect_match_uses_finite_angular_clip(self):
        pred = torch.tensor([[1.0, 0.0]], requires_grad=True)
        mask = torch.ones_like(pred, dtype=torch.bool)
        loss = spectral_contrast_loss(pred, pred.detach(), valid_ion_mask=mask)
        expected = 2 * torch.acos(torch.tensor(1.0 - 1e-6, dtype=torch.float32)) / math.pi
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_rejects_broadcasting_and_non_boolean_masks(self):
        pred = torch.ones(2, 3)
        mask = torch.ones_like(pred, dtype=torch.bool)
        for labels, invalid_mask in ((pred[:1], mask), (pred, mask[:1]), (pred, mask.float())):
            with self.subTest(labels=labels.shape, mask=invalid_mask.shape, dtype=invalid_mask.dtype):
                with self.assertRaises(ValueError):
                    spectral_contrast_loss(pred, labels, valid_ion_mask=invalid_mask)

    def test_preprocessed_tokens_and_ion_boundaries(self):
        dataset = SpectrumSimulationTheoreticalDataset(data_paths=[])
        target = np.zeros(882, dtype=np.float32)
        target[48] = 1.0
        mask = target.astype(bool)
        row = {
            "peptide_tokens": ["(acetyl)"] + ["A"] * 50,
            "sequence": "A" * 50,
            "precursor_mz": 410.0,
            "precursor_charge": 1,
            "activation_type": "HCD",
            "collision_energy_value": 25.0,
            "collision_energy_unit": "NCE",
            "theo_intensity_array": target,
            "valid_ion_mask": mask,
        }
        item = dataset._get_item(row)
        self.assertEqual(item["peptide_mask"].sum().item(), 52)
        self.assertEqual(item["nce"].item(), 0.25)
        for index in (98, 294):  # Neutral loss and charge above the precursor.
            mask[index] = True
            with self.assertRaises(ValueError):
                dataset._get_item(row)
            mask[index] = False
        row["sequence"] = "A" * 49
        row["peptide_tokens"].pop()
        with self.assertRaises(ValueError):  # Position 49 is padding for 49 residues.
            dataset._get_item(row)

    def test_dataset_preserves_explicit_mask(self):
        dataset = SpectrumSimulationTheoreticalDataset(data_paths=[])
        labels = np.zeros(882, dtype=np.float32)
        labels[0] = 1.0
        mask = np.zeros(882, dtype=np.bool_)
        mask[:2] = True
        row = {
            "modified_sequence": "PEPTIDE",
            "precursor_mz": 400.0,
            "precursor_charge": 2,
            "activation_type": "HCD",
            "NCE": 0.25,
            "theo_intensity_array": labels,
            "valid_ion_mask": mask,
        }
        batch_item = dataset._get_item(row)
        torch.testing.assert_close(batch_item["valid_ion_mask"], torch.from_numpy(mask))
        torch.testing.assert_close(batch_item["intensity_labels"], torch.from_numpy(labels))
        row["label_schema_version"] = "unknown"
        with self.assertRaises(ValueError):
            dataset._get_item(row)
        del row["label_schema_version"]
        del row["valid_ion_mask"]
        with self.assertRaises(ValueError):
            dataset._get_item(row)


if __name__ == "__main__":
    unittest.main()
