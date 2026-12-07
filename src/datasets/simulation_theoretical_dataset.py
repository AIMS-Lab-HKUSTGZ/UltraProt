from __future__ import annotations
import re
from typing import Dict
import torch
import numpy as np
from .mass_dataset import SpectrumDataset
from src.utils.constants import AA_TO_IDX, ACT_TO_IDX


class SpectrumSimulationTheoreticalDataset(SpectrumDataset):
    """
    Mass spectrum simulation dataset using precomputed theoretical b/y ion intensities.

    The intensity and validity vectors share the same flat layout:
    fragment charge, neutral-loss channel, ion series, cleavage position.
    """

    def __init__(
        self,
        data_paths: list[str],
        min_mz: float = 50.0,
        max_mz: float = 2000.0,
        bin_size: float = 0.1,
        max_by_charge: int = 3,
        neutral_loss_types: list[str] | None = None,
        rank=0,
        world_size=1,
        shuffle=True,
        mode="train",
        **kwargs
    ) -> None:
        super().__init__(
            data_paths=data_paths,
            rank=rank,
            world_size=world_size,
            shuffle=shuffle,
            mode=mode,
            min_mz=min_mz,
            max_mz=max_mz,
            **kwargs
        )

        self.min_mz = min_mz
        self.max_mz = max_mz
        self.bin_size = bin_size
        self.max_by_charge = max_by_charge
        self.neutral_loss_types = neutral_loss_types or ["None", "H2O", "NH3"]
        if self.neutral_loss_types[0] != "None":
            raise ValueError("The first channel must be the no-loss channel")
        self.by_per_pos = 2 * self.max_by_charge * len(self.neutral_loss_types)
        self.by_vector_dim = max(0, (self.max_len - 1) * self.by_per_pos)

    def _encode_sequence(self, row):
        if "peptide_tokens" in row:
            tokens = list(row["peptide_tokens"])
        else:
            tokens = re.split(r"(?<=.)(?=[A-Z])", row.get("modified_sequence") or "")
        if not tokens or any(not token or token.startswith("[") for token in tokens):
            raise ValueError("Expected residue tokens without special tokens")
        # An N-terminal modification occupies one encoder token but no cleavage position.
        residues = tokens[int(tokens[0].startswith("(")):]
        sequence = "".join(token[0] for token in residues)
        if not 2 <= len(residues) <= self.max_len or sequence != row.get("sequence", sequence):
            raise ValueError("Inconsistent peptide sequence or residue count")
        if any(not token[0].isupper() for token in residues):
            raise ValueError("Invalid residue token")
        aliases = {"I": "L", "C": "C(carbamidomethyl)"}
        try:
            ids = [AA_TO_IDX[aliases.get(t, t)] for t in tokens] + [AA_TO_IDX["[EOS]"]]
        except KeyError as exc:
            raise ValueError(f"Unknown peptide token: {exc}") from exc
        padded = torch.full((self.max_len + 2,), AA_TO_IDX["[PAD]"], dtype=torch.long)
        padded[:len(ids)] = torch.tensor(ids)
        return padded, padded.ne(AA_TO_IDX["[PAD]"]), sequence, "".join(tokens)

    @staticmethod
    def _nce(row):
        if "collision_energy_value" in row:
            value = float(row["collision_energy_value"])
            unit = row.get("collision_energy_unit")
            if unit == "NCE":
                value /= 100.0
            elif unit != "NCE_fraction":
                raise ValueError("Expected NCE or NCE_fraction for collision energy")
        else:
            value = float(row.get("NCE", 0.25))
        if not 0.0 <= value <= 1.0:
            raise ValueError("Normalized collision energy must lie in [0, 1]")
        return value

    def _ion_targets(self, row, length, charge):
        if "label_schema_version" in row and row["label_schema_version"] != "ultraprot_by882_v2_noloss_fixedCAM":
            raise ValueError("Unsupported fragment intensity label schema")
        if "valid_ion_mask" not in row or "theo_intensity_array" not in row:
            raise ValueError("Configuration II requires theo_intensity_array and valid_ion_mask")
        target = np.array(row["theo_intensity_array"], dtype=np.float32, copy=True)
        mask = np.array(row["valid_ion_mask"], copy=True)
        if target.shape != (self.by_vector_dim,) or mask.shape != target.shape or mask.dtype != np.bool_:
            raise ValueError(f"Expected {self.by_vector_dim} intensities and a matching boolean valid_ion_mask")
        if not np.isfinite(target).all() or (target < 0).any() or (target[~mask] != 0).any():
            raise ValueError("Intensities must be finite, nonnegative and zero outside valid_ion_mask")

        # Preserve exclusions from preprocessing, including ambiguous ion assignments.
        layout = mask.reshape(self.max_by_charge, len(self.neutral_loss_types), 2, self.max_len - 1)
        if layout[charge:].any() or layout[:, 1:].any() or layout[..., length - 1:].any():
            raise ValueError("valid_ion_mask includes unsupported charges, losses or cleavage positions")
        return torch.from_numpy(target), torch.from_numpy(mask)

    def _get_item(self, row) -> Dict:
        tokens, attention, sequence, peptide = self._encode_sequence(row)
        mz = float(row["precursor_mz"])
        charge = int(row["precursor_charge"])
        if not np.isfinite(mz) or mz <= 0 or not 1 <= charge <= 10 or charge != row["precursor_charge"]:
            raise ValueError("Invalid precursor mass or charge")
        target, mask = self._ion_targets(row, len(sequence), charge)
        return {
            "peptide_token": tokens,
            "peptide_mask": attention,
            "peptide": peptide,
            "intensity_labels": target,
            "valid_ion_mask": mask,
            "precursor": torch.tensor([mz, charge], dtype=torch.float32),
            "act_type": ACT_TO_IDX[row.get("activation_type", "HCD")],
            "nce": torch.tensor(self._nce(row), dtype=torch.float32),
            "meta_info": (row.get("experiment_name", ""), peptide),
        }
