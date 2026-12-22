from typing import Tuple
import torch
import numpy as np
import src.utils.spectrum as sus
from torch import Tensor
from src.utils.constants import AA_TO_IDX
import re

class BaseMassSpecDataset:
    """Spectrum dataset class supporting `.parquet`, `.ipc` and `.csv`."""
    def __init__(
        self,
        n_peaks: int = 200,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        max_len: int = 50, 
        **kwargs
    ) -> None:
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.max_len = max_len
        self.remove_precursor_tol = remove_precursor_tol
        self.min_intensity = min_intensity
    

    def _process_peptide(self, peptide: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process peptide sequences into tokens and masks"""
        # preprocessing
        peptide = peptide or ""  
        peptide = peptide.replace("I", "L")
        peptide = re.split(r"(?<=.)(?=[A-Z])", peptide)
        peptide = [
            'C(carbamidomethyl)' if x == 'C' else x 
            for x in peptide
        ]
        peptide += ["[EOS]"]
        
        # Tokenization
        pep_tokens = [
            AA_TO_IDX.get(aa, AA_TO_IDX['[PAD]']) 
            for aa in peptide
        ]
        
        # Fill/Cut off
        if len(pep_tokens) < self.max_len:
            mask = [True] * len(pep_tokens) + [False] * (self.max_len - len(pep_tokens))
            pep_tokens += [AA_TO_IDX['[PAD]']] * (self.max_len - len(pep_tokens))
        else:
            pep_tokens = pep_tokens[:self.max_len]
            mask = [True] * self.max_len
            
        return (
            torch.tensor(pep_tokens),
            torch.tensor(mask, dtype=torch.bool)
        )
        
    def _process_peaks(
        self,
        mz_array: Tensor,
        int_array: Tensor,
        precursor_mz: Tensor,
        precursor_charge: Tensor,
    ) -> Tensor:
        """Preprocess the spectrum by removing noise peaks and scaling the peak intensities.

        Parameters
        ----------
        mz_array : numpy.ndarray of shape (n_peaks,)
            The spectrum peak m/z values.
        int_array : numpy.ndarray of shape (n_peaks,)
            The spectrum peak intensity values.
        Returns
        -------
        torch.Tensor of shape (n_peaks, 2)
            A tensor of the spectrum with the m/z and intensity peak values.
        """
        mz_np = np.array(mz_array)
        int_np = np.array(int_array)
        
        initial_sort = None
        if len(mz_np) > 0:
            initial_sort = np.argsort(mz_np, kind="mergesort")
            mz_np = mz_np[initial_sort]
            int_np = int_np[initial_sort]
        
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mz_np,
            int_np,
        )
        try:
            spectrum.set_mz_range(self.min_mz, self.max_mz)
            if len(spectrum.mz) == 0:
                raise ValueError
            spectrum.remove_precursor_peak(self.remove_precursor_tol, "Da")
            if len(spectrum.mz) == 0:
                raise ValueError
            spectrum.filter_intensity(self.min_intensity, self.n_peaks)
            if len(spectrum.mz) == 0:
                raise ValueError
                
            if len(spectrum.mz) > 0:
                sort_indices = np.argsort(spectrum.mz)
                spectrum.mz = spectrum.mz[sort_indices]
                spectrum.intensity = spectrum.intensity[sort_indices]
                spectrum.filtered_original_indices = spectrum.filtered_original_indices[sort_indices]
            
            intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
            result = torch.tensor(np.array([spectrum.mz, intensities])).T.float()
            if result.shape[0] < self.n_peaks:
                padding = torch.zeros(self.n_peaks - result.shape[0], 2)
                result = torch.cat([result, padding], dim=0)
        except ValueError:
            # Replace invalid spectra by a dummy spectrum.
            result = torch.zeros(self.n_peaks, 2).float()

        filtered_orig = spectrum.get_filtered_original_indices()
        if initial_sort is not None and len(filtered_orig) > 0:
            filtered_orig = initial_sort[filtered_orig]
        return result, filtered_orig