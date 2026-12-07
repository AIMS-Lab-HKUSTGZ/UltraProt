from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class HierarchicalClusteringResult:
    """Hierarchical clustering output containing the linkage matrix and per-sample cluster IDs."""

    linkage_Z: np.ndarray  # shape [N-1, 4]
    cluster_id: np.ndarray  # shape [N], int32 from 1..k


def hierarchical_cluster_from_distance_matrix(
    dist_mat: np.ndarray,
    *,
    method: str = "average",
    metric: str = "precomputed",
    num_clusters: Optional[int] = None,
    distance_threshold: Optional[float] = None,
) -> HierarchicalClusteringResult:
    """
    Perform hierarchical clustering from a precomputed pairwise distance matrix.

    Args:
        dist_mat: Symmetric (N, N) distance matrix with zeros on the main diagonal.
        method: Linkage criterion (e.g., "average", "single", "complete", "ward").
        metric: Distance metric specification (retained for interface compatibility).
        num_clusters: Target number of clusters (mutually exclusive with ``distance_threshold``).
        distance_threshold: Distance cutoff for forming flat clusters
            (mutually exclusive with ``num_clusters``).
    """
    dist_mat = np.asarray(dist_mat, dtype=np.float64)
    if dist_mat.ndim != 2 or dist_mat.shape[0] != dist_mat.shape[1]:
        raise ValueError(f"dist_mat must be square, got {dist_mat.shape}")
    n = dist_mat.shape[0]
    if n < 2:
        return HierarchicalClusteringResult(linkage_Z=np.zeros((0, 4), dtype=np.float64), cluster_id=np.ones((n,), dtype=np.int32))

    # Condensed upper-triangular distance vector
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method=method)

    if (num_clusters is None) == (distance_threshold is None):
        raise ValueError("Provide exactly one of num_clusters or distance_threshold")

    if num_clusters is not None:
        cid = fcluster(Z, t=int(num_clusters), criterion="maxclust")
    else:
        cid = fcluster(Z, t=float(distance_threshold), criterion="distance")

    return HierarchicalClusteringResult(linkage_Z=Z, cluster_id=cid.astype(np.int32))

