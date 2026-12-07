"""Task adapters only map physical columns; they never select by identity/q."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from .schema import SCHEMA_VERSION, sha256, validate_frames


def opaque_key(parts) -> str:
    return hashlib.sha256(json.dumps(list(parts), ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def adapt_tables(spectra: pl.DataFrame, candidates: pl.DataFrame, spectrum_keys: list[str],
                 spectrum_columns: dict[str, str], candidate_columns: dict[str, str],
                 cysteine_mode: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mappings are canonical-name -> source-name, identical logic for all tasks.

    The chemistry argument describes sample preparation, not HLA/type of task.
    Explicit modified residues in peptide strings retain their own chemistry.
    """
    if cysteine_mode not in {"free", "carbamidomethyl"}:
        raise ValueError("Declare actual sample chemistry")
    allowed_s = {"mz_array", "intensity_array", "precursor_mz", "precursor_charge", "rt_seconds", "activation", "nce"}
    allowed_c = {"peptide", "native_score"}
    if set(spectrum_columns) - allowed_s or set(candidate_columns) - allowed_c:
        raise ValueError("Adapters may map only physical evidence fields")
    if not spectrum_keys or set(spectrum_keys) - set(spectra.columns) or set(spectrum_keys) - set(candidates.columns):
        raise ValueError("Explicit shared spectrum join keys are required")
    if spectra.select(spectrum_keys).unique().height != spectra.height:
        raise ValueError("Duplicate source spectrum keys; do not silently merge")
    id_map = {tuple(row): opaque_key(row) for row in spectra.select(spectrum_keys).iter_rows()}
    canonical_s = spectra.select([pl.col(source).alias(name) for name, source in spectrum_columns.items()])
    canonical_s = canonical_s.with_columns(
        pl.Series("spectrum_id", list(id_map.values())), pl.lit(cysteine_mode).alias("cysteine_mode"))
    c_keys = list(candidates.select(spectrum_keys).iter_rows())
    if any(key not in id_map for key in c_keys):
        raise ValueError("Source candidate does not map to one physical spectrum")
    canonical_c = candidates.select([pl.col(source).alias(name) for name, source in candidate_columns.items()])
    if "peptide" not in canonical_c.columns:
        raise ValueError("A candidate peptide mapping is required")
    spec_ids = [id_map[key] for key in c_keys]
    candidate_ids = [opaque_key([s, p, i]) for i, (s, p) in enumerate(zip(spec_ids, canonical_c["peptide"].to_list()))]
    canonical_c = canonical_c.with_columns(pl.Series("spectrum_id", spec_ids), pl.Series("candidate_id", candidate_ids))
    validate_frames(canonical_s, canonical_c)
    if canonical_c.height != candidates.height:
        raise AssertionError("Adapter changed the candidate universe")
    return canonical_s, canonical_c


def write_bundle(output: Path, spectra: pl.DataFrame, candidates: pl.DataFrame) -> Path:
    validate_frames(spectra, candidates)
    output.mkdir(parents=True, exist_ok=True)
    names = ["spectra.parquet", "candidates.parquet", "input_manifest.json"]
    if any((output / name).exists() for name in names):
        raise FileExistsError("A bundle already exists; do not overwrite inputs")
    spectra.write_parquet(output / names[0])
    candidates.write_parquet(output / names[1])
    manifest = {"schema_version": SCHEMA_VERSION,
        "spectra": {"path": names[0], "sha256": sha256(output / names[0])},
        "candidates": {"path": names[1], "sha256": sha256(output / names[1])}}
    path = output / names[2]
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path
