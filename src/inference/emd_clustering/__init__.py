"""
Earth Mover's Distance (EMD) computation and clustering utilities.

Capabilities:
- 1D EMD computation for experimental spectra (peak distributions) and peptides
  (theoretical fragment ion distributions).
- Export of metadata, pairwise edge tables, distance matrices, and clustering results
  for downstream analysis and visualization.
"""

from .emd import emd_1d
from .representations import spectrum_to_distribution, peptide_to_distribution
from .pairwise import pairwise_emd_edges, edges_to_distance_matrix
from .clustering import hierarchical_cluster_from_distance_matrix
from .pipeline import (
    compute_spectrum_emd_bundle,
    compute_peptide_emd_bundle,
    compute_spectrum_peptide_emd_pairs_from_datamodule,
)

__all__ = [
    "emd_1d",
    "spectrum_to_distribution",
    "peptide_to_distribution",
    "pairwise_emd_edges",
    "edges_to_distance_matrix",
    "hierarchical_cluster_from_distance_matrix",
    "compute_spectrum_emd_bundle",
    "compute_peptide_emd_bundle",
    "compute_spectrum_peptide_emd_pairs_from_datamodule",
]

