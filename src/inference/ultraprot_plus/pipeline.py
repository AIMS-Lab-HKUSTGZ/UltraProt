"""Shared inference entry point. Evidence completion and adaptation are separate."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .schema import COMMON_FEATURES, EVIDENCE_VERSION, load_bundle, sha256
from .teacher_forcing import TeacherForcingScorer

PREPROCESSING = {"n_peaks": 200, "min_mz": 50., "max_mz": 2500.,
                 "min_intensity": .01, "remove_precursor_tol": 2., "max_len": 50}


def teacher_forcing_bundle(manifest_path: Path, output: Path, model, vocabulary: dict[str, int],
                           processor, spectrum_batch_size: int = 8, candidate_batch_size: int = 64,
                           provenance: dict | None = None) -> dict:
    if spectrum_batch_size < 1:
        raise ValueError("Spectrum batch size must be positive")
    start = time.perf_counter()
    manifest, spectra, candidates = load_bundle(manifest_path)
    timings = {"input_hash_read_validate_seconds": time.perf_counter() - start,
               "peak_preprocessing_seconds": 0., "teacher_forcing_seconds": 0.}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Inference output is not empty; preserve earlier attempts")
    device = next(model.parameters()).device
    scorer = TeacherForcingScorer(model, vocabulary, candidate_batch_size)
    c_rows = candidates.to_dicts()
    by_spectrum: dict[str, list[int]] = {}
    for i, row in enumerate(c_rows):
        by_spectrum.setdefault(row["spectrum_id"], []).append(i)
    results = [{"tf_mean_logp": None, "tf_sum_logp": None, "tf_token_count": 0,
                "tf_eos_logp": None, "tf_status": "not_processed"} for _ in c_rows]
    spectrum_rows = spectra.to_dicts()
    for first in range(0, len(spectrum_rows), spectrum_batch_size):
        prep_start = time.perf_counter()
        batch = spectrum_rows[first:first + spectrum_batch_size]
        processed, precursors, rows, indices, peptides, chemistries = [], [], [], [], [], []
        for row in batch:
            candidate_rows = by_spectrum.get(row["spectrum_id"], [])
            if not candidate_rows:
                continue
            peaks, _ = processor._process_peaks(np.array(row["mz_array"]), np.array(row["intensity_array"]),
                                                row["precursor_mz"], int(row["precursor_charge"]))
            if not torch.isfinite(peaks).all() or not (peaks[:, 0] > 0).any():
                for i in candidate_rows:
                    results[i]["tf_status"] = "invalid_spectrum_after_native_preprocessing"
                continue
            s_index = len(processed)
            processed.append(peaks)
            precursors.append([row["precursor_mz"], row["precursor_charge"]])
            for i in candidate_rows:
                rows.append(i)
                indices.append(s_index)
                peptides.append(c_rows[i]["peptide"])
                chemistries.append(row["cysteine_mode"])
        timings["peak_preprocessing_seconds"] += time.perf_counter() - prep_start
        if not processed:
            continue
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        scoring_start = time.perf_counter()
        tensor = torch.stack(processed).to(device)
        p = torch.tensor(precursors, dtype=torch.float32, device=device)
        scored = scorer.score(tensor, tensor[..., 0] == 0, p, peptides, indices, chemistries)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["teacher_forcing_seconds"] += time.perf_counter() - scoring_start
        for i, score in zip(rows, scored):
            results[i] = score
    if any(row["tf_status"] == "not_processed" for row in results):
        raise AssertionError("Candidate coverage changed")
    writing_start = time.perf_counter()
    evidence = candidates.hstack(pl.DataFrame(results))
    evidence.write_parquet(output / "candidate_evidence.parquet")
    # Fixed common model inputs; providers not yet run remain explicitly missing.
    features = pl.DataFrame({name: pl.Series(name,
        evidence[name].to_list() if name in evidence.columns else [None] * evidence.height,
        dtype=pl.Float64) for name in COMMON_FEATURES})
    features.write_parquet(output / "features_only.parquet")
    ids = candidates.select("candidate_id", "spectrum_id")
    ids.write_parquet(output / "feature_row_map.parquet")
    timings["output_table_write_seconds"] = time.perf_counter() - writing_start
    receipt = {"schema_version": EVIDENCE_VERSION,
        "status": "PARTIAL_EVIDENCE_INFERENCE_COMPLETE_NOT_RANKER_READY", "production_ready": False,
        "input_manifest_sha256": sha256(manifest_path), "input_hashes": manifest,
        "candidate_rows": candidates.height, "spectra": spectra.height,
        "tf_status_counts": evidence.group_by("tf_status").len().to_dicts(),
        "common_features": COMMON_FEATURES, "computed_providers": ["teacher_forcing"] +
            (["provided_native_score"] if "native_score" in evidence.columns else []),
        "pending_providers": ["audited_spectral_similarity", "audited_RT", "physical_fragment_matching"],
        "agreement_provider_enabled": False,
        "teacher_forcing_definition": "mean raw next-token log probability including EOS, excluding DEC/PAD; native causal decoder input_ids pathway; no label smoothing or mass-logit processors",
        "preprocessing": PREPROCESSING, "spectrum_batch_size": spectrum_batch_size,
        "candidate_batch_size": candidate_batch_size, "frozen_model": True, "adaptation_performed": False,
        "identity_read_by_inference": False, "seconds": time.perf_counter() - start,
        "stage_timings": timings,
        "provenance": provenance or {},
        "code_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
        "outputs": {name: sha256(output / name) for name in ["candidate_evidence.parquet", "features_only.parquet", "feature_row_map.parquet"]}}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
