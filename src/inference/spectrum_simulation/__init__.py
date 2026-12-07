"""Spectrum simulation inference module."""
from .simulation import simulate_spectra, save_results_to_mgf, write_mgf_spectrum
from .spectrum_similarity import (
    load_mgf_spectra,
    calculate_similarity,
    compare_mgf_files,
    cosine_similarity,
    spectral_angle,
    pearson_correlation,
)

__all__ = [
    # Simulation functions
    "simulate_spectra",
    "save_results_to_mgf",
    "write_mgf_spectrum",
    # Spectrum similarity functions
    "load_mgf_spectra",
    "calculate_similarity",
    "compare_mgf_files",
    "cosine_similarity",
    "spectral_angle",
    "pearson_correlation",
]

