
from typing import Dict
import torch
import numpy as np
from .mass_dataset import SpectrumDataset
from src.utils.constants import ACT_TO_IDX
import src.utils.spectrum as sus


class SpectrumSimulationDataset(SpectrumDataset):
    """
    Mass spectrum simulation dataset with binned m/z intensity targets.
    """
    
    def __init__(
        self,
        data_paths: list[str],
        min_mz: float = 50.0,
        max_mz: float = 2000.0,
        bin_size: float = 0.1,
        rank=0,
        world_size=1,
        shuffle=True,
        mode="train",
        **kwargs
    ) -> None:
        """
        Initialize the spectrum simulation dataset.
        
        Args:
            data_paths: List of paths to input Parquet files or directories.
            min_mz: Minimum m/z value for binning.
            max_mz: Maximum m/z value for binning.
            bin_size: Width of each m/z bin in Da.
            rank: Current distributed process rank.
            world_size: Total number of distributed processes.
            shuffle: Whether to shuffle samples.
            mode: Dataset split mode ('train', 'val', or 'test').
            **kwargs: Additional keyword arguments passed to the parent class.
        """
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
        
        # Compute number of m/z bins
        self.mz_bins = int((max_mz - min_mz) / bin_size)
        self.neutral_loss_types = {"None", "H2O", "NH3"}
        self.max_by_charge = 6
    
    def _mz_to_bin(self, mz_values: torch.Tensor) -> torch.Tensor:
        """
        Convert m/z values to discrete bin indices.
        
        Args:
            mz_values: Tensor of m/z values with shape [n_peaks].
            
        Returns:
            bin_indices: Tensor of bin indices with shape [n_peaks].
        """

        bin_indices = torch.floor((mz_values - self.min_mz) / self.bin_size).long()
        # Clamp indices to the valid range [0, mz_bins)
        bin_indices = torch.clamp(bin_indices, min=0, max=self.mz_bins - 1)
        return bin_indices

    def _get_by_bin_mask_from_annotations(
        self,
        mz_values: torch.Tensor,
        filtered_indices: np.ndarray,
        peak_types: list,
        neutral_loss: list,
        peak_charges: list,
    ) -> torch.Tensor:
        """
        Construct a binary bin mask from annotated b/y fragment ion peaks.
        """
        mask = torch.zeros(self.mz_bins, dtype=torch.bool)
        if len(filtered_indices) == 0:
            return mask

        try:
            peak_types = [peak_types[idx] for idx in filtered_indices]
            neutral_loss = [neutral_loss[idx] for idx in filtered_indices]
            peak_charges = [peak_charges[idx] for idx in filtered_indices]
        except Exception:
            return mask

        valid_mz = mz_values
        if valid_mz.numel() == 0:
            return mask

        keep_mask = []
        for ion_type, _, _ in zip(peak_types, neutral_loss, peak_charges):
            keep_mask.append(ion_type != 0)

        keep_mask = torch.tensor(keep_mask, dtype=torch.bool)
        if keep_mask.numel() == 0 or not keep_mask.any():
            return mask

        mz_tensor = valid_mz[keep_mask]
        if mz_tensor.numel() == 0:
            return mask

        mz_bin_indices = self._mz_to_bin(mz_tensor)
        mask[mz_bin_indices] = True
        return mask
    
    def _get_item(self, row) -> Dict:
        """
        Process a single spectrum sample into binned m/z intensity targets.
        
        Args:
            row: Dictionary representing a single Parquet row.
            
        Returns:
            Dictionary containing binned spectrum intensity labels and metadata.
        """
        # Extract raw spectrum arrays
        mz_array = np.array(row["mz_array"], dtype=np.float64)
        int_array = np.array(row["intensity_array"], dtype=np.float32)
        
        # Tokenize peptide sequence
        pep_tokens, pep_attention_mask = self._process_peptide(
            row.get("modified_sequence", "")
        )
        
        # Preprocess spectrum with MsmsSpectrum
        precursor_mz = float(row["precursor_mz"])
        precursor_charge = int(row["precursor_charge"])
        
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mz_array,
            int_array,
        )
        
        spectrum.set_mz_range(self.min_mz, self.max_mz)
        spectrum.remove_precursor_peak(self.remove_precursor_tol, "Da")
        
        # Convert filtered peaks to PyTorch tensors
        if len(spectrum.mz) > 0:
            valid_mz = torch.from_numpy(spectrum.mz).float()
            valid_intensity = torch.from_numpy(spectrum.intensity).float()
        else:
            valid_mz = torch.empty(0, dtype=torch.float32)
            valid_intensity = torch.empty(0, dtype=torch.float32)
        
        # Map m/z values to bin indices
        mz_bin_indices = self._mz_to_bin(valid_mz)  # [n_valid_peaks]
        
        # Initialize dense intensity target vector across all m/z bins
        intensity_labels = torch.zeros(self.mz_bins, dtype=torch.float32)
        
        if len(mz_bin_indices) > 0:
            # Accumulate peak intensities into their corresponding m/z bins
            intensity_labels.scatter_reduce_(
                dim=0,
                index=mz_bin_indices,
                src=valid_intensity,
                reduce='sum',
                include_self=False
            )
        
        # Apply square-root transformation
        intensity_labels = torch.sqrt(intensity_labels + 1e-8)
        
        by_bin_mask = self._get_by_bin_mask_from_annotations(
            mz_values=valid_mz,
            filtered_indices=spectrum.get_filtered_original_indices(),
            peak_types=row.get("peak_types", []),
            neutral_loss=row.get("neutral_loss", []),
            peak_charges=row.get("peak_charges", []),
        )
        
        result = {
            'peptide_token': pep_tokens,
            'peptide_mask': pep_attention_mask,
            'peptide': row.get('modified_sequence', ''),
            'intensity_labels': intensity_labels,  # [mz_bins] intensity per bin
            'by_bin_mask': by_bin_mask,  # [mz_bins] mask for b/y ions (including neutral losses)
            'precursor': torch.tensor([row["precursor_mz"], row["precursor_charge"]], dtype=torch.float32),
            'act_type': ACT_TO_IDX.get(row.get("activation_type", "UNK"), 0),
            'meta_info': (row.get('experiment_name', ''), row.get('modified_sequence', '')),
        }
        
        return result

