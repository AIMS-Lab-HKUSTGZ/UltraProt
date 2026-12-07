from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .emd import Distribution1D


@dataclass(frozen=True)
class SpectrumMeta:
    """Spectrum metadata for provenance tracking and visualization."""

    spectrum_id: str
    title: str
    precursor_mz: float
    charge: int
    sequence: str = ""
    file: str = ""
    spectrum_file_index: int = -1


@dataclass(frozen=True)
class PeptideMeta:
    """Peptide metadata for provenance tracking and visualization."""

    peptide_id: str
    peptide: str
    charge: int
    decoy: bool = False
    mass: Optional[float] = None


def spectrum_to_distribution(
    mz: np.ndarray,
    intensity: np.ndarray,
    *,
    max_peaks: int = 200,
    mz_min: Optional[float] = None,
    mz_max: Optional[float] = None,
    intensity_power: float = 1.0,
) -> Distribution1D:
    """
    Convert an experimental spectrum into a normalized 1D distribution (positions=m/z, weights=intensity).

    Processing steps:
        - Filter to finite m/z and intensity values with intensity > 0 within optional [mz_min, mz_max].
        - Retain the top-``max_peaks`` most intense peaks.
        - Apply power scaling (``intensity_power``) to peak intensities and normalize weights to sum to 1.
    """
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    if mz.size == 0 or intensity.size == 0:
        return Distribution1D(np.array([], dtype=np.float64), np.array([], dtype=np.float64))

    keep = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
    if mz_min is not None:
        keep &= mz >= float(mz_min)
    if mz_max is not None:
        keep &= mz <= float(mz_max)
    mz = mz[keep]
    intensity = intensity[keep]
    if mz.size == 0:
        return Distribution1D(np.array([], dtype=np.float64), np.array([], dtype=np.float64))

    # Retain top-k peaks by intensity
    if max_peaks is not None and mz.size > int(max_peaks):
        k = int(max_peaks)
        idx = np.argpartition(-intensity, k - 1)[:k]
        mz = mz[idx]
        intensity = intensity[idx]

    # Pass m/z values directly to Wasserstein computation without binning
    w = np.power(intensity, float(intensity_power))
    return Distribution1D(mz, w).normalized()


def peptide_to_distribution(
    sequence: str,
    charge: int,
    *,
    max_charge: int = 3,
    ion_mz_tolerance_merge: Optional[float] = None,
) -> Distribution1D:
    """
    Convert a peptide sequence and charge state into a normalized 1D distribution
    of theoretical b/y fragment ion m/z values with uniform weights.

    Notes:
        - Reuses ``src.inference.spectrum_simulation.spectrum_similarity.get_by_ion_mz_list``
          for consistent theoretical fragment m/z calculation across the codebase.
        - Assigns uniform unit mass to each fragment ion prior to normalization.
        - Optionally merges adjacent fragment m/z values within ``ion_mz_tolerance_merge``.
    """
    from src.inference.spectrum_simulation.spectrum_similarity import get_by_ion_mz_list

    seq = (sequence or "").strip()
    if not seq:
        return Distribution1D(np.array([], dtype=np.float64), np.array([], dtype=np.float64))

    mz_list = get_by_ion_mz_list(seq, int(charge), max_charge=int(max_charge))
    if not mz_list:
        return Distribution1D(np.array([], dtype=np.float64), np.array([], dtype=np.float64))

    mz = np.array(sorted(mz_list), dtype=np.float64)
    if ion_mz_tolerance_merge is not None and mz.size > 1:
        tol = float(ion_mz_tolerance_merge)
        merged = [mz[0]]
        for v in mz[1:]:
            if abs(v - merged[-1]) <= tol:
                merged[-1] = 0.5 * (merged[-1] + v)
            else:
                merged.append(v)
        mz = np.array(merged, dtype=np.float64)

    w = np.ones_like(mz, dtype=np.float64)
    return Distribution1D(mz, w).normalized()

