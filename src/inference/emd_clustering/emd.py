from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance


@dataclass(frozen=True)
class Distribution1D:
    """Discrete 1D distribution defined by support positions ``x`` and weights ``w`` (normalized to sum to 1)."""

    x: np.ndarray  # shape [N]
    w: np.ndarray  # shape [N]

    def normalized(self) -> "Distribution1D":
        x = np.asarray(self.x, dtype=np.float64)
        w = np.asarray(self.w, dtype=np.float64)
        if x.ndim != 1 or w.ndim != 1 or x.shape[0] != w.shape[0]:
            raise ValueError(f"x/w must be 1D and same length, got x={x.shape}, w={w.shape}")
        if x.size == 0:
            return Distribution1D(
                x=np.array([], dtype=np.float64),
                w=np.array([], dtype=np.float64),
            )

        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        s = float(w.sum())
        if s <= 0:
            # Guard against all-zero weights by falling back to a uniform distribution
            w = np.ones_like(w, dtype=np.float64) / float(len(w))
        else:
            w = w / s

        return Distribution1D(x=x, w=w)


def emd_1d(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray) -> float:
    """
    Compute the 1D Earth Mover's Distance (Wasserstein-1 distance).

    Notes:
        - In 1D, ``scipy.stats.wasserstein_distance`` equals the Earth Mover's Distance.
        - ``x`` denotes support positions (e.g., peak or fragment m/z values) and ``w`` denotes
          associated weights (e.g., peak intensities or uniform weights).
    """
    d1 = Distribution1D(x1, w1).normalized()
    d2 = Distribution1D(x2, w2).normalized()
    if d1.x.size == 0 or d2.x.size == 0:
        return float("nan")
    return float(wasserstein_distance(d1.x, d2.x, u_weights=d1.w, v_weights=d2.w))

