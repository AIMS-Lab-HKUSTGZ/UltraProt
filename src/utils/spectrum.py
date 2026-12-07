import numpy as np
from typing import Optional

import torch

class MsmsSpectrum:
    """Mass spectrometry data processing class, simulating core functionality of Proteowizard/MSConvert tools."""
    def __init__(
        self,
        spectrum_id: str,
        precursor_mz: float,
        precursor_charge: int,
        mz_array: np.ndarray,
        intensity_array: np.ndarray,
    ):
        """Initialize mass spectrometry data."""
        self.id = spectrum_id
        self.precursor_mz = precursor_mz
        self.precursor_charge = precursor_charge
        self.mz = mz_array.astype(np.float64)
        self.intensity = intensity_array.astype(np.float32)

        # Peak index tracking
        self.original_peak_indices = np.arange(len(self.mz))
        self.filtered_original_indices = self.original_peak_indices.copy()

        # Backup of original data
        self._original_mz = self.mz.copy()
        self._original_intensity = self.intensity.copy()
        
        # Preprocessing state flag
        self._is_processed = False

    def set_mz_range(self, min_mz: float, max_mz: float) -> None:
        """Set m/z range filter."""
        mask = (self.mz >= min_mz) & (self.mz <= max_mz)
        self._apply_mask(mask)

    def remove_precursor_peak(
        self, 
        tolerance: float, 
        unit: str = "Da"
    ) -> None:
        """Remove precursor ion peak."""
        if unit == "ppm":
            tol = self.precursor_mz * tolerance * 1e-6
        else:
            tol = tolerance
            
        mask = np.abs(self.mz - self.precursor_mz) > tol
        self._apply_mask(mask)

    def filter_intensity(
        self, 
        min_intensity: float, 
        max_peaks: Optional[int] = None
    ) -> None:
        """Intensity filtering and peak selection."""
        # Relative intensity filtering
        if self.intensity.size > 0:
            max_int = np.max(self.intensity)
            mask = self.intensity >= (min_intensity * max_int)
            self._apply_mask(mask)
        
        # Peak count limit
        if max_peaks is not None and len(self.mz) > max_peaks:
            idx = np.argsort(self.intensity)[-max_peaks:]
            self.mz = self.mz[idx]
            self.intensity = self.intensity[idx]
            self.filtered_original_indices = self.filtered_original_indices[idx]

    def scale_intensity(self, method: str = "root", degree: int = 1) -> None:
        """Intensity scaling methods."""
        if method == "root":
            self.intensity = np.power(self.intensity, 1/degree)
        elif method == "log":
            self.intensity = np.log1p(self.intensity)
        elif method == "rank":
            self.intensity = np.argsort(np.argsort(self.intensity))

    def normalize_intensity(self, norm_type: str = "max") -> None:
        """Intensity normalization."""
        if norm_type == "max" and self.intensity.size > 0:
            self.intensity /= np.max(self.intensity)
        elif norm_type == "sum" and np.sum(self.intensity) > 0:
            self.intensity /= np.sum(self.intensity)
        elif norm_type == "euclidean" and np.linalg.norm(self.intensity) > 0:
            self.intensity /= np.linalg.norm(self.intensity)

    def reset(self) -> None:
        """Reset to original data."""
        self.mz = self._original_mz.copy()
        self.intensity = self._original_intensity.copy()
        self.filtered_original_indices = self.original_peak_indices.copy()
        self._is_processed = False

    def _apply_mask(self, mask: np.ndarray) -> None:
        """Apply boolean mask to filter peaks."""
        self.mz = self.mz[mask]
        self.intensity = self.intensity[mask]
        self.filtered_original_indices = self.filtered_original_indices[mask]
        self._is_processed = True

    def to_tensor(self) -> torch.Tensor:
        """Convert to PyTorch tensor [n_peaks, 2]."""
        return torch.tensor(np.column_stack([self.mz, self.intensity]), dtype=torch.float32)
    
    def get_filtered_original_indices(self) -> np.ndarray:
        return self.filtered_original_indices.copy()
    @property
    def n_peaks(self) -> int:
        """Current number of peaks."""
        return len(self.mz)

    def __repr__(self) -> str:
        return f"MsmsSpectrum(id={self.id}, peaks={self.n_peaks}, precursor={self.precursor_mz}m/z@{self.precursor_charge}+)"


def tensorize_spectrum(spectrum, max_mz, max_peaks):
    """Convert spectrum data to tensor format with peak selection and padding."""
    idx = spectrum['m/z array'] < max_mz 
    _mz_array = spectrum['m/z array'][idx]
    _intensities = spectrum['intensity array'][idx]
    
    # Handle edge case where all intensities are zero
    if _intensities.max() == 0:
        _intensities = np.ones_like(_intensities)
    else:
        _intensities /= _intensities.max()
    
    n_peaks = len(_mz_array)
    assert len(_intensities) == n_peaks
    # Select top peaks if peak count exceeds max_peaks
    if n_peaks > max_peaks:
        indexes = sorted(range(0, n_peaks),
                         key=lambda x: _intensities[x])[-max_peaks:]
        indexes = sorted(indexes)
        _mz_array = _mz_array[indexes]
        _intensities = _intensities[indexes]
        assert len(_mz_array) == max_peaks
    
    # Create spectrum array
    spectrum_array = np.array([_mz_array, _intensities], dtype=np.float32)
    
    # Ensure proper padding to max_peaks
    current_peaks = spectrum_array.shape[1]
    if current_peaks < max_peaks:
        spectrum_array = np.pad(spectrum_array, ((0, 0), (0, max_peaks - current_peaks)),
                              mode="constant", constant_values=0)
    
    # Final assertion to ensure correct size
    assert spectrum_array.shape == (2, max_peaks), f"Expected shape (2, {max_peaks}), got {spectrum_array.shape}"
    
    return spectrum_array


def spectrum_collate_fn(spectrum_batch):
    """Custom collate function for spectrum data, handling variable tensor sizes."""
    if not spectrum_batch:
        return {}
    
    # Get all keys from the first item
    keys = spectrum_batch[0].keys()
    batch = {}
    
    for key in keys:
        values = [item[key] for item in spectrum_batch]
        
        if key == 'spectrum':
            # Handle spectrum tensors - ensure they're all the same size
            # Find the maximum size across all spectra
            max_size = max(tensor.shape[1] if len(tensor.shape) > 1 else tensor.shape[0] for tensor in values)
            
            # Pad all tensors to the same size
            padded_tensors = []
            for tensor in values:
                if len(tensor.shape) == 1:
                    # Handle 1D tensors (shouldn't happen but just in case)
                    tensor = tensor.unsqueeze(0)
                
                if tensor.shape[1] < max_size:
                    # Pad with zeros
                    padding = torch.zeros(tensor.shape[0], max_size - tensor.shape[1], dtype=tensor.dtype)
                    tensor = torch.cat([tensor, padding], dim=1)
                elif tensor.shape[1] > max_size:
                    # Truncate if somehow larger
                    tensor = tensor[:, :max_size]
                
                padded_tensors.append(tensor)
            
            batch[key] = torch.stack(padded_tensors)
            
        elif key == 'mask':
            # Handle mask tensors - ensure they're all the same size
            max_size = max(tensor.shape[0] if len(tensor.shape) > 0 else 0 for tensor in values)
            
            padded_masks = []
            for tensor in values:
                if tensor.shape[0] < max_size:
                    # Pad with False (assuming boolean mask)
                    padding = torch.zeros(max_size - tensor.shape[0], dtype=tensor.dtype, device=tensor.device)
                    tensor = torch.cat([tensor, padding], dim=0)
                elif tensor.shape[0] > max_size:
                    # Truncate if somehow larger
                    tensor = tensor[:max_size]
                
                padded_masks.append(tensor)
            
            batch[key] = torch.stack(padded_masks)
            
        elif key in ['charge', 'pre_mz', 'rt', 'scan', 'index']:
            # Handle scalar values
            batch[key] = torch.tensor(values, dtype=torch.float32)
            
        elif key in ['true_sequence', 'true_modified_sequence', 'instrument', 'experiment_name', 'activation_type']:
            # Handle string values - keep as lists
            batch[key] = values
            
        elif key == 'raw_spectrum':
            # Handle raw spectrum data - keep as list
            batch[key] = values
            
        else:
            # For other tensor types, try to stack them
            try:
                batch[key] = torch.stack(values)
            except RuntimeError as e:
                # If stacking fails, keep as list
                print(f"Warning: Could not stack tensors for key '{key}': {e}")
                batch[key] = values
    
    return batch