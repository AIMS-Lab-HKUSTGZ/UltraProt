from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .pairwise import EdgeEMD
from .representations import PeptideMeta, SpectrumMeta


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """Save a DataFrame as Parquet when requested, falling back to CSV if no Parquet engine is available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
            return path
        except Exception:
            csv_path = path.with_suffix(".csv")
            df.to_csv(csv_path, index=False)
            return csv_path
    else:
        df.to_csv(path, index=False)
        return path


def save_edges(edges: Sequence[EdgeEMD], path: Path) -> Path:
    df = pd.DataFrame([asdict(e) for e in edges])
    return save_dataframe(df, path)


def save_meta_spectra(meta: Sequence[SpectrumMeta], path: Path) -> Path:
    df = pd.DataFrame([asdict(m) for m in meta])
    return save_dataframe(df, path)


def save_meta_peptides(meta: Sequence[PeptideMeta], path: Path) -> Path:
    df = pd.DataFrame([asdict(m) for m in meta])
    return save_dataframe(df, path)


def save_distance_matrix(dist_mat: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(dist_mat, dtype=np.float64))
    return path


def save_linkage(Z: np.ndarray, path: Path) -> Path:
    """Save a hierarchical clustering linkage matrix in ``.npy`` format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(Z, dtype=np.float64))
    return path


def load_peptide_meta_from_database_dir(database_dir: Path) -> List[PeptideMeta]:
    """
    Load peptide metadata from a ``database_search`` output directory.

    Supports ``metadata.pkl`` dictionaries with ``peptides``, ``decoys``, and optional ``masses`` fields.
    """
    database_dir = Path(database_dir)
    meta_file = database_dir / "metadata.pkl"
    if not meta_file.exists():
        raise FileNotFoundError(f"metadata.pkl not found in {database_dir}")
    with open(meta_file, "rb") as f:
        meta = pickle.load(f)
    peptides = meta.get("peptides") or []
    decoys = meta.get("decoys") or [False] * len(peptides)
    masses = meta.get("masses")  # Optional
    out: List[PeptideMeta] = []
    for i, pep in enumerate(peptides):
        out.append(
            PeptideMeta(
                peptide_id=f"pep_{i}",
                peptide=str(pep),
                charge=1,
                decoy=bool(decoys[i]) if i < len(decoys) else False,
                mass=float(masses[i]) if masses is not None and i < len(masses) and masses[i] is not None else None,
            )
        )
    return out


def load_spectrum_meta_from_mgf(mgf_path: Path) -> List[SpectrumMeta]:
    """
    Load spectrum metadata (including sequence annotations when present) from an MGF file.

    Reuses the project's MGF parser to ensure consistent field conventions.
    """
    from src.inference.spectrum_simulation.spectrum_similarity import load_mgf_spectra_with_meta

    spectra = load_mgf_spectra_with_meta(str(mgf_path))
    out: List[SpectrumMeta] = []
    for idx, (title, s) in enumerate(spectra.items()):
        out.append(
            SpectrumMeta(
                spectrum_id=str(title),
                title=str(s.get("title", title)),
                precursor_mz=float(s.get("precursor_mz", 0.0)),
                charge=int(s.get("charge", 1)),
                sequence=str(s.get("sequence", "") or ""),
                file=str(mgf_path),
                spectrum_file_index=int(idx),
            )
        )
    return out

