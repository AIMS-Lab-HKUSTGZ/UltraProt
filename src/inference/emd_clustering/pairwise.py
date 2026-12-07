from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .emd import Distribution1D, emd_1d


@dataclass(frozen=True)
class EdgeEMD:
    """Pairwise EMD edge record between two indexed items."""

    i: int
    j: int
    id_i: str
    id_j: str
    emd: float


def _emd_pair(args: Tuple[int, int, str, str, Distribution1D, Distribution1D]) -> EdgeEMD:
    i, j, id_i, id_j, di, dj = args
    return EdgeEMD(i=i, j=j, id_i=id_i, id_j=id_j, emd=emd_1d(di.x, di.w, dj.x, dj.w))


def pairwise_emd_edges(
    ids: Sequence[str],
    dists: Sequence[Distribution1D],
    *,
    pairs: Optional[Iterable[Tuple[int, int]]] = None,
    max_workers: Optional[int] = None,
) -> List[EdgeEMD]:
    """
    Compute pairwise 1D EMD values and return an edge list (with ``i < j`` by default).

    Args:
        ids: Unique identifier for each sample (for joining with metadata tables).
        dists: Sequence of 1D distributions (pre-normalized recommended).
        pairs: Optional iterable of index pairs to evaluate; defaults to all upper-triangular pairs.
        max_workers: Maximum number of worker threads for parallel evaluation.
    """
    if len(ids) != len(dists):
        raise ValueError("ids and dists length mismatch")
    n = len(ids)
    if pairs is None:
        pairs = ((i, j) for i in range(n) for j in range(i + 1, n))

    tasks = [(i, j, ids[i], ids[j], dists[i], dists[j]) for (i, j) in pairs]
    if not tasks:
        return []

    max_workers = max_workers or min(32, (len(tasks) if len(tasks) > 0 else 1))
    out: List[EdgeEMD] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_emd_pair, t) for t in tasks]
        for fut in as_completed(futures):
            out.append(fut.result())
    out.sort(key=lambda e: (e.i, e.j))
    return out


def edges_to_distance_matrix(
    ids: Sequence[str],
    edges: Sequence[EdgeEMD],
    *,
    fill_diagonal: float = 0.0,
) -> np.ndarray:
    """Convert an edge list into a symmetric (N, N) distance matrix, filling missing entries with NaN."""
    n = len(ids)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    np.fill_diagonal(mat, float(fill_diagonal))
    for e in edges:
        mat[e.i, e.j] = float(e.emd)
        mat[e.j, e.i] = float(e.emd)
    return mat

