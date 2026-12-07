from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .clustering import hierarchical_cluster_from_distance_matrix
from .io import (
    load_peptide_meta_from_database_dir,
    load_spectrum_meta_from_mgf,
    save_dataframe,
    save_distance_matrix,
    save_edges,
    save_linkage,
    save_meta_peptides,
    save_meta_spectra,
)
from .pairwise import edges_to_distance_matrix, pairwise_emd_edges
from .representations import PeptideMeta, SpectrumMeta, peptide_to_distribution, spectrum_to_distribution


@dataclass(frozen=True)
class PairMeta:
    """Metadata for a spectrum-peptide pair used in downstream analysis and visualization."""

    pair_index: int
    experiment_name: str
    peptide: str
    precursor_mz: float
    precursor_charge: int


def compute_spectrum_emd_bundle(
    mgf_path: Path,
    out_dir: Path,
    *,
    max_peaks: int = 200,
    mz_min: Optional[float] = None,
    mz_max: Optional[float] = None,
    intensity_power: float = 1.0,
    max_workers: Optional[int] = None,
    cluster_num: Optional[int] = None,
    cluster_distance_threshold: Optional[float] = None,
    cluster_method: str = "average",
) -> Dict[str, Path]:
    """
    Load spectra from an MGF file, compute pairwise EMD, and export analysis artifacts.

    Output files:
        - ``meta_spectra.(parquet|csv)``
        - ``edges_emd.(parquet|csv)`` with columns ``(i, j, id_i, id_j, emd)``
        - ``dist_mat.npy``
        - ``linkage.npy`` and ``clusters.(parquet|csv)`` when clustering is enabled
    """
    mgf_path = Path(mgf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load spectra and metadata
    from src.inference.spectrum_simulation.spectrum_similarity import load_mgf_spectra_with_meta

    spectra = load_mgf_spectra_with_meta(str(mgf_path))
    meta = load_spectrum_meta_from_mgf(mgf_path)

    ids = [m.spectrum_id for m in meta]
    dists = []
    for m in meta:
        s = spectra.get(m.spectrum_id) or spectra.get(m.title)
        if s is None:
            dists.append(spectrum_to_distribution(np.array([]), np.array([])))
            continue
        dists.append(
            spectrum_to_distribution(
                s.get("mz", np.array([])),
                s.get("intensity", np.array([])),
                max_peaks=max_peaks,
                mz_min=mz_min,
                mz_max=mz_max,
                intensity_power=intensity_power,
            )
        )

    edges = pairwise_emd_edges(ids, dists, max_workers=max_workers)
    dist_mat = edges_to_distance_matrix(ids, edges)

    paths: Dict[str, Path] = {}
    paths["meta"] = save_meta_spectra(meta, out_dir / "meta_spectra.parquet")
    paths["edges"] = save_edges(edges, out_dir / "edges_emd.parquet")
    paths["dist_mat"] = save_distance_matrix(dist_mat, out_dir / "dist_mat.npy")

    if (cluster_num is not None) or (cluster_distance_threshold is not None):
        res = hierarchical_cluster_from_distance_matrix(
            dist_mat,
            method=cluster_method,
            num_clusters=cluster_num,
            distance_threshold=cluster_distance_threshold,
        )
        paths["linkage"] = save_linkage(res.linkage_Z, out_dir / "linkage.npy")
        df_clusters = pd.DataFrame({"spectrum_id": ids, "cluster_id": res.cluster_id.astype(int)})
        paths["clusters"] = save_dataframe(df_clusters, out_dir / "clusters.parquet")

    return paths


def compute_peptide_emd_bundle(
    database_dir: Path,
    out_dir: Path,
    *,
    charge: int = 1,
    max_charge: int = 3,
    ion_mz_tolerance_merge: Optional[float] = None,
    max_workers: Optional[int] = None,
    cluster_num: Optional[int] = None,
    cluster_distance_threshold: Optional[float] = None,
    cluster_method: str = "average",
) -> Dict[str, Path]:
    """
    Load peptides from a ``database_search`` directory, build theoretical fragment
    distributions, and compute pairwise EMD.
    """
    database_dir = Path(database_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_peptide_meta_from_database_dir(database_dir)
    # Charge state is specified externally since peptide databases typically omit per-peptide charges
    meta = [
        PeptideMeta(
            peptide_id=m.peptide_id,
            peptide=m.peptide,
            charge=int(charge),
            decoy=m.decoy,
            mass=m.mass,
        )
        for m in meta
    ]
    ids = [m.peptide_id for m in meta]
    dists = [
        peptide_to_distribution(
            m.peptide,
            m.charge,
            max_charge=max_charge,
            ion_mz_tolerance_merge=ion_mz_tolerance_merge,
        )
        for m in meta
    ]

    edges = pairwise_emd_edges(ids, dists, max_workers=max_workers)
    dist_mat = edges_to_distance_matrix(ids, edges)

    paths: Dict[str, Path] = {}
    paths["meta"] = save_meta_peptides(meta, out_dir / "meta_peptides.parquet")
    paths["edges"] = save_edges(edges, out_dir / "edges_emd.parquet")
    paths["dist_mat"] = save_distance_matrix(dist_mat, out_dir / "dist_mat.npy")

    if (cluster_num is not None) or (cluster_distance_threshold is not None):
        res = hierarchical_cluster_from_distance_matrix(
            dist_mat,
            method=cluster_method,
            num_clusters=cluster_num,
            distance_threshold=cluster_distance_threshold,
        )
        paths["linkage"] = save_linkage(res.linkage_Z, out_dir / "linkage.npy")
        df_clusters = pd.DataFrame({"peptide_id": ids, "cluster_id": res.cluster_id.astype(int)})
        paths["clusters"] = save_dataframe(df_clusters, out_dir / "clusters.parquet")

    return paths


def _batch_to_numpy(arr: torch.Tensor) -> np.ndarray:
    return arr.detach().cpu().numpy()


def compute_spectrum_peptide_emd_pairs_from_datamodule(
    cfg_datasets,
    *,
    num_workers: Optional[int] = None,
    pin_memory: bool = True,
    out_dir: Path,
    max_peaks: Optional[int] = None,
    mz_min: Optional[float] = None,
    mz_max: Optional[float] = None,
    intensity_power: float = 1.0,
    max_charge: int = 3,
    ion_mz_tolerance_merge: Optional[float] = None,
) -> Dict[str, Path]:
    """
    Compute spectrum-peptide EMD pairs over batches from ``PretrainDataModule`` and save outputs.

    Notes:
        - Reads test splits from ``cfg_datasets.test_paths``.
        - For each sample, constructs the experimental spectrum distribution (m/z vs. intensity)
          and the theoretical peptide fragment distribution (b/y ions), then computes their 1D EMD.
        - Exports paired tables:
            * ``meta_pairs.parquet``: per-pair metadata
            * ``emd_pairs.parquet``: per-pair EMD values
    """
    from src.datasets.datamodule import PretrainDataModule
    from .emd import emd_1d

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. DataModule & DataLoader
    dm = PretrainDataModule(cfg_datasets, num_workers=num_workers or 4, pin_memory=pin_memory)
    dm.setup(stage="test")
    loader = dm.test_dataloader()

    pair_meta: List[PairMeta] = []
    emd_records: List[Dict] = []
    pair_idx = 0

    # 2. Compute spectrum-peptide EMD per batch
    for batch in loader:
        spectra = batch["spectrum"]  # [B, n_peaks, 2]
        spectrum_mask = batch["spectrum_mask"]  # [B, n_peaks]
        precursor = batch["precursor"]  # [B, 2] -> (mz, charge)
        peptides = batch["peptide"]  # list[str] or length-B sequence
        meta_info = batch.get("meta_info", None)
        print(type(batch["meta_info"]), len(batch["meta_info"]), batch["meta_info"][0])

        B = spectra.shape[0]

        spectra_np = _batch_to_numpy(spectra)  # [B, n_peaks, 2]
        mask_np = _batch_to_numpy(spectrum_mask)  # [B, n_peaks]
        precursor_np = _batch_to_numpy(precursor)  # [B, 2]

        # Normalize batch structure of meta_info
        exp_list = None
        pep_list = None
        if meta_info is not None:
            # PyTorch default collate transposes per-sample (exp, pep) pairs into:
            #   meta_info = ([exp_0, ..., exp_{B-1}], [pep_0, ..., pep_{B-1}])
            # Also support a length-B sequence of (exp, pep) pairs.
            if isinstance(meta_info, (tuple, list)):
                if len(meta_info) == B:
                    # Sequence of (exp, pep) pairs of length B
                    exp_list = [str(mi[0]) for mi in meta_info]
                    pep_list = [str(mi[1]) if len(mi) > 1 else "" for mi in meta_info]
                elif len(meta_info) == 2 and all(
                    isinstance(mi, (tuple, list)) or isinstance(mi, (list, tuple)) or True for mi in meta_info
                ):
                    # Pair of length-B sequences: ([exp_0..exp_{B-1}], [pep_0..pep_{B-1}])
                    exp_candidate, pep_candidate = meta_info
                    if hasattr(exp_candidate, "__len__") and len(exp_candidate) == B:
                        exp_list = [str(x) for x in exp_candidate]
                    if hasattr(pep_candidate, "__len__") and len(pep_candidate) == B:
                        pep_list = [str(x) for x in pep_candidate]

        for i in range(B):
            mz_int = spectra_np[i]  # [n_peaks, 2]
            mask_i = mask_np[i].astype(bool)
            valid = ~mask_i

            mz = mz_int[valid, 0]
            intensity = mz_int[valid, 1]

            dist_spec = spectrum_to_distribution(
                mz,
                intensity,
                max_peaks=max_peaks or getattr(cfg_datasets, "n_peaks", 200),
                mz_min=mz_min,
                mz_max=mz_max,
                intensity_power=intensity_power,
            )

            pep_seq = peptides[i]
            charge = int(precursor_np[i, 1]) if precursor_np.shape[1] > 1 else 1
            dist_pep = peptide_to_distribution(
                pep_seq,
                charge,
                max_charge=max_charge,
                ion_mz_tolerance_merge=ion_mz_tolerance_merge,
            )

            emd_val = emd_1d(dist_spec.x, dist_spec.w, dist_pep.x, dist_pep.w)

            # Prefer unpacked batch-level exp_list / pep_list when available
            exp_name = exp_list[i] if exp_list is not None else ""
            pep_meta = pep_list[i] if pep_list is not None else pep_seq

            meta = PairMeta(
                pair_index=pair_idx,
                experiment_name=str(exp_name),
                peptide=str(pep_meta),
                precursor_mz=float(precursor_np[i, 0]),
                precursor_charge=charge,
            )
            pair_meta.append(meta)

            emd_records.append(
                {
                    "pair_index": pair_idx,
                    "emd_spectrum_peptide": float(emd_val),
                }
            )

            pair_idx += 1

    # 3. Save outputs using the shared save_dataframe helper
    df_meta = pd.DataFrame([asdict(m) for m in pair_meta])
    df_emd = pd.DataFrame(emd_records)

    paths: Dict[str, Path] = {}
    paths["meta_pairs"] = save_dataframe(df_meta, out_dir / "meta_pairs.parquet")
    paths["emd_pairs"] = save_dataframe(df_emd, out_dir / "emd_pairs.parquet")

    return paths


