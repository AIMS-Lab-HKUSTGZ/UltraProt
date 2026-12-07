"""One strict physical-input contract, independent of task and evaluation labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

SCHEMA_VERSION = "ultraprot-plus-input-v1"
EVIDENCE_VERSION = "ultraprot-plus-evidence-v3-tf-no-agreement"
COMMON_FEATURES = (
    "native_score", "tf_mean_logp", "spectral_cosine",
    "rt_error", "fragment_coverage", "matched_intensity", "matched_ions",
    "precursor_error", "fragment_error",
)
SPECTRA_REQUIRED = {
    "spectrum_id", "mz_array", "intensity_array", "precursor_mz",
    "precursor_charge", "cysteine_mode",
}
SPECTRA_OPTIONAL = {"rt_seconds", "activation", "nce"}
CANDIDATE_REQUIRED = {"candidate_id", "spectrum_id", "peptide"}
CANDIDATE_OPTIONAL = {"native_score"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_frames(spectra: pl.DataFrame, candidates: pl.DataFrame) -> None:
    """Unknown columns fail closed; labels belong in a separate evaluator file."""
    for frame, required, optional, name, key in [
        (spectra, SPECTRA_REQUIRED, SPECTRA_OPTIONAL, "spectra", "spectrum_id"),
        (candidates, CANDIDATE_REQUIRED, CANDIDATE_OPTIONAL, "candidates", "candidate_id"),
    ]:
        missing = required - set(frame.columns)
        extra = set(frame.columns) - required - optional
        if missing or extra:
            raise ValueError(f"{name}: missing={sorted(missing)}, forbidden/unknown={sorted(extra)}")
        if frame.is_empty():
            raise ValueError(f"{name} is empty")
        for field in required:
            if frame[field].null_count():
                raise ValueError(f"{name}.{field} contains nulls")
        if frame[key].n_unique() != frame.height:
            raise ValueError(f"{name}.{key} is not unique; do not silently drop candidates")
        if any(not isinstance(x, str) or not x for x in frame[key].to_list()):
            raise ValueError(f"{name}.{key} must contain nonempty opaque strings")
    if not set(candidates["spectrum_id"].to_list()) <= set(spectra["spectrum_id"].to_list()):
        raise ValueError("Candidate references an absent spectrum")
    if any(not isinstance(p, str) or not p for p in candidates["peptide"].to_list()):
        raise ValueError("Candidate peptides must be nonempty strings")
    for row in spectra.iter_rows(named=True):
        mz = np.asarray(row["mz_array"], dtype=float)
        intensity = np.asarray(row["intensity_array"], dtype=float)
        if mz.ndim != 1 or mz.shape != intensity.shape:
            raise ValueError("Peak arrays must be one-dimensional and aligned")
        if not np.isfinite(mz).all() or not np.isfinite(intensity).all():
            raise ValueError("Nonfinite peak data")
        if (mz <= 0).any() or (intensity < 0).any():
            raise ValueError("Invalid m/z or negative intensity")
        z = row["precursor_charge"]
        if not np.isfinite(float(z)) or float(z) != int(z) or not 1 <= int(z) <= 10:
            raise ValueError("Unsupported precursor charge")
        if not np.isfinite(row["precursor_mz"]) or row["precursor_mz"] <= 0:
            raise ValueError("Invalid precursor m/z")
        if row["cysteine_mode"] not in {"free", "carbamidomethyl"}:
            raise ValueError("cysteine_mode must explicitly declare free or carbamidomethyl")


def load_bundle(manifest_path: Path) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    manifest = json.loads(manifest_path.read_text())
    required = {"schema_version", "spectra", "candidates"}
    optional = {"description"}
    if set(manifest) - required - optional or required - set(manifest):
        raise ValueError("Unknown/missing input manifest fields; evaluation metadata is separate")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported input schema version")
    paths = {}
    for name in ["spectra", "candidates"]:
        item = manifest[name]
        if set(item) != {"path", "sha256"}:
            raise ValueError("Every input must declare path and SHA256")
        path = Path(item["path"])
        path = path if path.is_absolute() else manifest_path.parent / path
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Input hash mismatch: {name}")
        paths[name] = path
    # Read only after physical-file hashes are checked; reject extra fields.
    spectra, candidates = pl.read_parquet(paths["spectra"]), pl.read_parquet(paths["candidates"])
    validate_frames(spectra, candidates)
    return manifest, spectra, candidates


def model_matrix(frame: pl.DataFrame) -> np.ndarray:
    """Only the common feature table may enter adaptation; fixed order + masks."""
    if set(frame.columns) != set(COMMON_FEATURES):
        raise ValueError("Adaptation accepts exactly the common feature whitelist, no metadata")
    values = frame.select(COMMON_FEATURES).to_numpy().astype(np.float32)
    missing = ~np.isfinite(values)
    return np.concatenate([np.where(missing, 0., values), missing.astype(np.float32)], axis=1)


def load_adaptation_features(evidence_dir: Path) -> np.ndarray:
    """The ranker entry point must not treat pending providers as valid missing data."""
    receipt = json.loads((evidence_dir / "receipt.json").read_text())
    if receipt.get("production_ready") is not True or receipt.get("pending_providers"):
        raise ValueError("Evidence providers/audits are incomplete; adaptation is not permitted")
    if receipt.get("common_features") != list(COMMON_FEATURES):
        raise ValueError("Feature contract differs from the common nine-field TF definition")
    if receipt.get("schema_version") != EVIDENCE_VERSION:
        raise ValueError("Evidence version is incompatible; archived feature definitions cannot be mixed")
    path = evidence_dir / "features_only.parquet"
    if sha256(path) != receipt.get("outputs", {}).get(path.name):
        raise ValueError("Evidence feature hash mismatch")
    return model_matrix(pl.read_parquet(path))
