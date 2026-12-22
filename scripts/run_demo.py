#!/usr/bin/env python3
"""End-to-end verification & quickstart demo for pi-UltraProt and UltraProt+.

Runs all six core tasks plus UltraProt+ run-adaptive candidate rescoring on the
bundled 45-spectrum human IgG1 trypsin subset (examples/demo_igg1_trypsin.mgf):

  1. Contrastive spectrum-peptide database search (Config I)
  2. Mass-constrained de novo peptide sequencing, beam=5 (Config I)
  3. Unsupervised hierarchical spectral clustering (Config I)
  4. Fragment-ion intensity prediction, 882-dim (Config II)
  5. Indexed retention time (iRT) prediction + Huber calibration (Config III)
  6. Collision cross-section (CCS) prediction in A^2 (Config IV)
  7. UltraProt+ 9-feature identity-blind evidence + Algorithm S1 CatBoost rescoring
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import adjusted_rand_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.base_dataset import BaseMassSpecDataset
from src.inference.spectrum_simulation.simulation import compute_backbone_by_coordinates
from src.inference.ultraprot_plus.rescoring import (
    COMMON_FEATURES,
    compute_tdc_qvalues,
    rescore_runs,
    select_top_psm_per_spectrum,
)
from src.inference.ultraprot_plus.teacher_forcing import TeacherForcingScorer, tokenize_candidate
from src.models.ultraprot import UltraProt
from src.models.ultraprot_property import UltraProtProperty
from src.models.ultraprot_simu import UltraProtSimu
from src.utils.ckpt_loader import CheckpointLoader
from src.utils.constants import AA_TO_IDX, ACT_TO_IDX, IDX_TO_AA

PROTON = 1.007276467
WATER = 18.0105647
ISOTOPE_DELTA = 1.0033548378
AA_MASSES = dict(
    zip(
        "ACDEFGHIKLMNPQRSTVWY",
        [
            71.037114, 103.009185, 115.026943, 129.042593, 147.068414,
            57.021464, 137.058912, 113.084064, 128.094963, 113.084064,
            131.040485, 114.042927, 97.052764, 128.058578, 156.101111,
            87.032028, 101.047670, 99.068414, 186.079313, 163.063329,
        ],
    )
)
MOD_DELTAS = {"carbamidomethyl": 57.021464, "ox": 15.994915, "deamide": 0.984016}
TOKEN_RE = re.compile(r"([A-Z])(?:\(([^)]+)\))?")

IRT_MEAN, IRT_STD = 55.939142, 43.670212
CCS_MEAN, CCS_STD = 475.545205, 109.083740


def parse_mgf(path: Path) -> list[dict]:
    records = []
    meta, mz, inten = {}, [], []
    in_block = False
    with path.open() as fh:
        for raw in fh:
            line = raw.strip()
            if line == "BEGIN IONS":
                in_block, meta, mz, inten = True, {}, [], []
            elif line == "END IONS":
                in_block = False
                records.append({
                    "spectrum_id": f"spec_{int(meta.get('SCANS', len(records) + 1)):03d}",
                    "title": meta.get("TITLE", ""),
                    "precursor_mz": float(meta["PEPMASS"].split()[0]),
                    "precursor_charge": int(meta["CHARGE"].replace("+", "").strip()),
                    "rt_seconds": float(meta["RTINSECONDS"]) if "RTINSECONDS" in meta else float("nan"),
                    "true_seq": meta.get("SEQ", ""),
                    "mz_array": np.asarray(mz, dtype=np.float64),
                    "intensity_array": np.asarray(inten, dtype=np.float64),
                })
            elif in_block and line:
                if "=" in line:
                    k, v = line.split("=", 1)
                    meta[k.strip()] = v.strip()
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        mz.append(float(parts[0]))
                        inten.append(float(parts[1]))
    return records


def parse_fasta(path: Path) -> list[dict]:
    entries = []
    header = None
    seq_parts: list[str] = []
    with path.open() as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    entries.append({
                        "entry_id": header,
                        "peptide": "".join(seq_parts),
                        "is_decoy": header.startswith("DECOY_"),
                    })
                header = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if header is not None:
        entries.append({
            "entry_id": header,
            "peptide": "".join(seq_parts),
            "is_decoy": header.startswith("DECOY_"),
        })
    return entries


def residue_masses(peptide: str) -> list[float]:
    masses = []
    pos = 0
    for m in TOKEN_RE.finditer(peptide):
        if m.start() != pos:
            raise ValueError(f"Unsupported peptide syntax: {peptide}")
        aa, mod = m.group(1), m.group(2)
        val = AA_MASSES[aa]
        if mod:
            val += MOD_DELTAS[mod]
        elif aa == "C":
            val += 57.021464
        masses.append(val)
        pos = m.end()
    if pos != len(peptide):
        raise ValueError(f"Incomplete peptide parse: {peptide}")
    return masses


def neutral_mass(peptide: str) -> float:
    return sum(residue_masses(peptide)) + WATER


def min_isotope_ppm(obs_mz: float, charge: int, theo_neutral: float) -> float:
    obs_neutral = charge * (obs_mz - PROTON)
    return min(
        abs((obs_neutral - k * ISOTOPE_DELTA - theo_neutral) / theo_neutral * 1e6)
        for k in (0, 1, 2)
    )


def nearest_peaks(mz: np.ndarray, targets: np.ndarray, tol: float):
    if len(mz) == 0:
        return np.zeros(len(targets), dtype=int), np.full(len(targets), np.inf), np.zeros(len(targets), dtype=bool)
    right = np.searchsorted(mz, targets).clip(0, len(mz) - 1)
    left = (right - 1).clip(0, len(mz) - 1)
    use_left = np.abs(mz[left] - targets) <= np.abs(mz[right] - targets)
    idx = np.where(use_left, left, right)
    err = np.abs(mz[idx] - targets)
    return idx, err, (err <= tol) & (targets > 0)


def compute_physical_features(peptide: str, spec: dict, tol: float = 0.02) -> dict:
    masses = residue_masses(peptide)
    prefix = np.cumsum(masses)[:-1]
    total = sum(masses)
    z = int(spec["precursor_charge"])
    max_z = min(2, z)
    ions = np.concatenate([
        arr
        for ch in range(1, max_z + 1)
        for arr in ((prefix + ch * PROTON) / ch, (total - prefix + WATER + ch * PROTON) / ch)
    ])
    mz = spec["mz_array"]
    inten = spec["intensity_array"]
    pos = inten > 0
    mz, inten = mz[pos], inten[pos]
    order = np.argsort(mz)
    mz, inten = mz[order], inten[order]
    idx, err, good = nearest_peaks(mz, ions, tol)
    cleavage = np.tile(np.arange(len(prefix)), 2 * max_z)
    ppm = min_isotope_ppm(spec["precursor_mz"], z, total + WATER)
    return {
        "precursor_error": float(ppm),
        "fragment_coverage": float(len(np.unique(cleavage[good])) / len(prefix)),
        "matched_intensity": float(inten[np.unique(idx[good])].sum() / max(float(inten.sum()), 1e-12)),
        "matched_ions": int(good.sum()),
        "fragment_error": float(np.median(err[good])) if good.any() else float("nan"),
    }


def compute_spectral_cosine(spec: dict, coords: np.ndarray, pred: np.ndarray, tol: float = 0.02) -> float:
    mz, inten = spec["mz_array"], spec["intensity_array"]
    pos = inten > 0
    mz, inten = mz[pos], inten[pos]
    order = np.argsort(mz)
    mz, inten = mz[order], inten[order]
    valid = np.isfinite(coords) & (coords >= 50.0) & (coords <= 2000.0)
    if not valid.any() or len(mz) == 0:
        return float("nan")
    idx, _, good = nearest_peaks(mz, coords[valid], tol)
    obs = np.where(good, inten[idx], 0.0)
    pv = pred[valid].astype(np.float64)
    denom = float(np.linalg.norm(obs) * np.linalg.norm(pv))
    return float(np.dot(obs, pv) / denom) if denom > 0 else float("nan")


def huber_rt_calibrate(pred_x: np.ndarray, obs_y: np.ndarray, n_iter: int = 12) -> tuple[float, float] | None:
    """Robust affine calibration matching Supplementary Note 3 (OLS init + 12 Huber IRLS steps)."""
    ok = np.isfinite(pred_x) & np.isfinite(obs_y)
    x, y = pred_x[ok], obs_y[ok]
    if len(x) < 8 or float(np.std(x)) <= 1e-9:
        return None
    X = np.column_stack([x, np.ones_like(x)])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(n_iter):
        resid = y - X @ coef
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = max(1.4826 * mad, 1.0)
        cutoff = 1.345 * scale
        abs_r = np.abs(resid)
        w = np.where(abs_r <= cutoff, 1.0, cutoff / np.maximum(abs_r, 1e-12))
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    slope, intercept = float(coef[0]), float(coef[1])
    if not (math.isfinite(slope) and math.isfinite(intercept) and slope > 0):
        return None
    return slope, intercept


def normalize_il(seq: str) -> str:
    return seq.replace("I", "L")


def strip_tokens(seq: str) -> list[str]:
    return [m.group(0).replace("I", "L") for m in TOKEN_RE.finditer(seq)]


def decode_tokens(token_ids: torch.Tensor) -> str:
    pad_id = AA_TO_IDX["[PAD]"]
    eos_id = AA_TO_IDX["[EOS]"]
    dec_id = AA_TO_IDX["[DEC]"]
    cls_id = AA_TO_IDX["[CLS]"]
    out = []
    for tid in token_ids.tolist():
        if tid == eos_id:
            break
        if tid in (pad_id, dec_id, cls_id):
            continue
        out.append(IDX_TO_AA[tid])
    return "".join(out)


def encode_token_batch(peptides: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    toks = [list(tokenize_candidate(p, AA_TO_IDX, "carbamidomethyl").token_ids) for p in peptides]
    max_l = max(len(t) for t in toks)
    pad = AA_TO_IDX["[PAD]"]
    ids = torch.tensor([t + [pad] * (max_l - len(t)) for t in toks], dtype=torch.long, device=device)
    return ids, ids != pad


def default_device() -> str:
    """Prefer CUDA, then the Apple Metal backend, then CPU."""
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple GPU (MPS)"
    return device.type.upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    parser.add_argument("--mgf", type=Path, default=REPO_ROOT / "examples/demo_igg1_trypsin.mgf")
    parser.add_argument("--fasta", type=Path, default=REPO_ROOT / "examples/demo_database.fasta")
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "src/configs/model/model_default.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/demo_run")
    parser.add_argument(
        "--device", default=None,
        help="PyTorch device override. By default, use CUDA, then Apple MPS, then CPU.",
    )
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--mass-tol-ppm", type=float, default=20.0)
    args = parser.parse_args()

    t_total = time.perf_counter()
    device = torch.device(args.device if args.device is not None else default_device())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fn in ("ultraprot_pretrain.pt", "ultraprot_intensity.pt", "ultraprot_rt.pt", "ultraprot_ccs.pt"):
        if not (args.weights_dir / fn).exists():
            raise FileNotFoundError(
                f"Missing checkpoint {args.weights_dir / fn}. "
                "Download weights with: python scripts/download_weights.py --output-dir weights"
            )

    cfg = yaml.safe_load(args.model_config.read_text())
    med_cfg = dict(cfg["med_config"])

    spectra = parse_mgf(args.mgf)
    db_entries = parse_fasta(args.fasta)
    print(f"[INFO] Device={device} | Spectra={len(spectra)} | Library={len(db_entries)} "
          f"(targets={sum(not e['is_decoy'] for e in db_entries)}, "
          f"decoys={sum(e['is_decoy'] for e in db_entries)})")

    # Preprocess MS/MS peaks using UltraProt's native preprocessor
    processor = BaseMassSpecDataset(
        n_peaks=200, min_mz=50.0, max_mz=2500.0,
        min_intensity=0.01, remove_precursor_tol=2.0, max_len=50,
    )
    peak_tensors = []
    prec_list = []
    for s in spectra:
        peaks, _ = processor._process_peaks(
            s["mz_array"], s["intensity_array"], s["precursor_mz"], s["precursor_charge"]
        )
        peak_tensors.append(peaks)
        prec_list.append([s["precursor_mz"], float(s["precursor_charge"])])
    spec_tensor = torch.stack(peak_tensors).to(device)
    spec_mask = spec_tensor[..., 0] == 0
    prec_tensor = torch.tensor(prec_list, dtype=torch.float32, device=device)

    timings: dict[str, float] = {}

    # ---------------- Load Config I (Pretrain) ----------------
    t0 = time.perf_counter()
    model_pre = UltraProt(med_config=med_cfg, embed_dim=cfg["embed_dim"], max_charge=cfg["max_charge"])
    CheckpointLoader.load_model_only(str(args.weights_dir / "ultraprot_pretrain.pt"), model_pre, strict=True)
    model_pre = model_pre.to(device).eval().requires_grad_(False)
    if device.type == "mps":
        # PyTorch 2.8 lacks the nested-tensor mask check on Metal.
        # Keep the standard padded encoder and its original padding mask.
        model_pre.spectrum_encoder.transformer_encoder.use_nested_tensor = False
    pre_params = sum(p.numel() for p in set(model_pre.parameters()))
    timings["load_config_i_sec"] = round(time.perf_counter() - t0, 3)

    # ---------------- Task 1: Contrastive Database Search ----------------
    t0 = time.perf_counter()
    with torch.inference_mode():
        _, _, _, spec_emb = model_pre.encode_spectrum(spec_tensor, spec_mask, prec_tensor)
        db_peps = [e["peptide"] for e in db_entries]
        pep_ids, pep_mask = encode_token_batch(db_peps, device)
        _, pep_emb = model_pre.encode_peptide(pep_ids, pep_mask)
        sim_matrix = (spec_emb @ pep_emb.T).float().cpu().numpy()
        spec_emb_np = spec_emb.float().cpu().numpy()

    db_masses = np.asarray([neutral_mass(e["peptide"]) for e in db_entries], dtype=np.float64)
    search_rows = []
    candidate_pool = []
    cand_counter = 0
    full_lib_hits = 0
    mass_win_hits = 0

    for si, s in enumerate(spectra):
        scores_row = sim_matrix[si]
        best_full = int(np.argmax(scores_row))
        if normalize_il(db_entries[best_full]["peptide"]) == normalize_il(s["true_seq"]):
            full_lib_hits += 1

        # Mass-filtered candidates (within +/- mass_tol_ppm across isotope offsets 0/1/2)
        in_win = [
            di for di, dm in enumerate(db_masses)
            if min_isotope_ppm(s["precursor_mz"], s["precursor_charge"], dm) <= args.mass_tol_ppm
        ]
        # Sort by native embedding cosine score descending
        in_win.sort(key=lambda di: float(scores_row[di]), reverse=True)
        # Ensure at least top-6 candidates so every spectrum enters competition cleanly
        if len(in_win) < 6:
            extra = [int(i) for i in np.argsort(-scores_row) if int(i) not in in_win]
            in_win.extend(extra[: 6 - len(in_win)])
        in_win = in_win[:12]

        top_di = in_win[0]
        is_hit = normalize_il(db_entries[top_di]["peptide"]) == normalize_il(s["true_seq"])
        if is_hit:
            mass_win_hits += 1
        search_rows.append({
            "spectrum_id": s["spectrum_id"],
            "true_seq": s["true_seq"],
            "top1_peptide": db_entries[top_di]["peptide"],
            "is_decoy": db_entries[top_di]["is_decoy"],
            "native_score": round(float(scores_row[top_di]), 5),
            "n_candidates": len(in_win),
            "correct_il": bool(is_hit),
        })
        for di in in_win:
            cand_counter += 1
            candidate_pool.append({
                "candidate_id": f"cand_{cand_counter:05d}",
                "source_run": "IgG1_Heavy_Chain_Trypsin_1",
                "spectrum_idx": si,
                "spectrum_id": s["spectrum_id"],
                "peptide": db_entries[di]["peptide"],
                "is_decoy": bool(db_entries[di]["is_decoy"]),
                "native_score": float(scores_row[di]),
            })

    pd.DataFrame(search_rows).to_csv(args.output_dir / "database_search_top1.tsv", sep="\t", index=False)
    timings["task1_database_search_sec"] = round(time.perf_counter() - t0, 3)
    print(f"[Task 1] Database Search: mass-window top-1 = {mass_win_hits}/{len(spectra)} "
          f"({100*mass_win_hits/len(spectra):.1f}%) | unmasked full-library top-1 = "
          f"{full_lib_hits}/{len(spectra)} ({100*full_lib_hits/len(spectra):.1f}%)")

    # ---------------- Task 2: Mass-Constrained De Novo Sequencing ----------------
    t0 = time.perf_counter()
    denovo_rows = []
    exact_il = 0
    matched_aa_total = pred_aa_total = true_aa_total = 0
    batch_sz = 16
    with torch.inference_mode():
        for start in range(0, len(spectra), batch_sz):
            end = min(start + batch_sz, len(spectra))
            topk, _ = model_pre.denovo_infer_with_mass_constraint(
                precursor=prec_tensor[start:end],
                spectrum=spec_tensor[start:end],
                spectrum_mask=spec_mask[start:end],
                max_length=50,
                beams=args.beams,
                mass_tolerance_da=0.5,
            )
            for offset, cands in enumerate(topk):
                s = spectra[start + offset]
                best = cands[0]
                pred_seq = decode_tokens(best["sequence"])
                conf = float(best["total_score"].item())
                hit = normalize_il(pred_seq) == normalize_il(s["true_seq"])
                if hit:
                    exact_il += 1
                t_toks = strip_tokens(s["true_seq"])
                p_toks = strip_tokens(pred_seq)
                true_aa_total += len(t_toks)
                pred_aa_total += len(p_toks)
                # Position-aligned prefix/suffix match summary (lightweight check)
                matched_aa_total += sum(a == b for a, b in zip(t_toks, p_toks))
                denovo_rows.append({
                    "spectrum_id": s["spectrum_id"],
                    "charge": s["precursor_charge"],
                    "precursor_mz": round(s["precursor_mz"], 4),
                    "true_seq": s["true_seq"],
                    "pred_seq": pred_seq,
                    "confidence": round(conf, 5),
                    "exact_match_il": bool(hit),
                })
    pd.DataFrame(denovo_rows).to_csv(args.output_dir / "denovo_predictions.tsv", sep="\t", index=False)
    timings["task2_denovo_sec"] = round(time.perf_counter() - t0, 3)
    print(f"[Task 2] De Novo (beam={args.beams}, mass-constrained): exact I/L match = "
          f"{exact_il}/{len(spectra)} ({100*exact_il/len(spectra):.1f}%)")

    # ---------------- Task 3: Unsupervised Spectral Clustering ----------------
    t0 = time.perf_counter()
    dists = pdist(spec_emb_np, metric="euclidean")
    Z = linkage(dists, method="average")
    true_labels = [normalize_il(s["true_seq"]) for s in spectra]
    n_true_clusters = len(set(true_labels))
    pred_clusters = fcluster(Z, t=n_true_clusters, criterion="maxclust")
    ari = float(adjusted_rand_score(true_labels, pred_clusters))

    cos_mat = spec_emb_np @ spec_emb_np.T
    intra, inter = [], []
    for i in range(len(spectra)):
        for j in range(i + 1, len(spectra)):
            if true_labels[i] == true_labels[j]:
                intra.append(float(cos_mat[i, j]))
            else:
                inter.append(float(cos_mat[i, j]))
    # Cluster purity
    df_cl = pd.DataFrame({
        "spectrum_id": [s["spectrum_id"] for s in spectra],
        "true_seq_il": true_labels,
        "cluster_id": pred_clusters.astype(int),
    })
    purity = float(df_cl.groupby("cluster_id")["true_seq_il"].apply(lambda g: g.value_counts().iloc[0]).sum() / len(df_cl))
    df_cl.to_csv(args.output_dir / "clustering_assignments.tsv", sep="\t", index=False)
    timings["task3_clustering_sec"] = round(time.perf_counter() - t0, 3)
    print(f"[Task 3] Spectral Clustering (average linkage, k={n_true_clusters}): "
          f"purity={purity:.3f}, ARI={ari:.3f}, intra-cos={np.mean(intra):.3f} vs inter-cos={np.mean(inter):.3f}")

    # ---------------- Teacher Forcing for UltraProt+ (reuse frozen Config I) ----------------
    t0 = time.perf_counter()
    tf_scorer = TeacherForcingScorer(model_pre, AA_TO_IDX, 64)
    tf_out = tf_scorer.score(
        spec_tensor,
        spec_mask,
        prec_tensor,
        [c["peptide"] for c in candidate_pool],
        [c["spectrum_idx"] for c in candidate_pool],
        ["carbamidomethyl"] * len(candidate_pool),
    )
    for c, res in zip(candidate_pool, tf_out):
        c["tf_mean_logp"] = res["tf_mean_logp"] if res["tf_mean_logp"] is not None else float("nan")
    timings["ultraprot_plus_teacher_forcing_sec"] = round(time.perf_counter() - t0, 3)

    del model_pre
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- Task 4: Fragment-Ion Intensity Prediction (Config II) ----------------
    t0 = time.perf_counter()
    model_sim = UltraProtSimu(med_config=med_cfg, max_len=50, max_by_charge=3)
    CheckpointLoader.load_model_only(str(args.weights_dir / "ultraprot_intensity.pt"), model_sim, strict=True)
    model_sim = model_sim.to(device).eval().requires_grad_(False)
    sim_params = sum(p.numel() for p in set(model_sim.parameters()))

    coord_cache: dict[tuple[str, int], np.ndarray] = {}
    def get_coords(pep: str, charge: int, max_eval_charge: int = 3) -> np.ndarray:
        key = (pep, min(max_eval_charge, int(charge)))
        if key not in coord_cache:
            coord_cache[key] = compute_backbone_by_coordinates(
                pep, max_len=50, max_by_charge=3, precursor_charge=key[1], cysteine_mode="carbamidomethyl"
            )
        return coord_cache[key]

    # True-peptide fragment cosine similarity across all 45 spectra
    with torch.inference_mode():
        t_ids, t_mask = encode_token_batch([s["true_seq"] for s in spectra], device)
        act_hcd = torch.full((len(spectra),), ACT_TO_IDX["HCD"], dtype=torch.long, device=device)
        nce_def = torch.full((len(spectra),), 0.25, dtype=torch.float32, device=device)
        true_preds = model_sim(t_ids, t_mask, prec_tensor, act_hcd, nce_def)["intensity_predictions"].float().cpu().numpy()

    true_cosines = []
    for si, s in enumerate(spectra):
        coords = get_coords(s["true_seq"], s["precursor_charge"], max_eval_charge=2)
        if coords is not None:
            true_cosines.append(compute_spectral_cosine(s, np.asarray(coords), true_preds[si], tol=0.02))
        else:
            true_cosines.append(float("nan"))

    # Candidate-pool fragment cosine for UltraProt+
    with torch.inference_mode():
        for start in range(0, len(candidate_pool), 128):
            chunk = candidate_pool[start : start + 128]
            c_ids, c_mask = encode_token_batch([c["peptide"] for c in chunk], device)
            c_prec = torch.tensor(
                [[spectra[c["spectrum_idx"]]["precursor_mz"], float(spectra[c["spectrum_idx"]]["precursor_charge"])]
                 for c in chunk],
                dtype=torch.float32, device=device,
            )
            c_act = torch.full((len(chunk),), ACT_TO_IDX["HCD"], dtype=torch.long, device=device)
            c_nce = torch.full((len(chunk),), 0.25, dtype=torch.float32, device=device)
            preds = model_sim(c_ids, c_mask, c_prec, c_act, c_nce)["intensity_predictions"].float().cpu().numpy()
            for j, c in enumerate(chunk):
                coords = get_coords(c["peptide"], spectra[c["spectrum_idx"]]["precursor_charge"], max_eval_charge=3)
                c["spectral_cosine"] = (
                    compute_spectral_cosine(spectra[c["spectrum_idx"]], np.asarray(coords), preds[j], tol=0.02)
                    if coords is not None else float("nan")
                )

    finite_cos = [v for v in true_cosines if math.isfinite(v)]
    finite_sa = [1.0 - 2.0 * math.acos(max(-1.0, min(1.0, v))) / math.pi for v in finite_cos]
    timings["task4_intensity_sec"] = round(time.perf_counter() - t0, 3)
    print(f"[Task 4] Fragment Intensity (Config II): "
          f"median cosine = {np.median(finite_cos):.4f}, mean = {np.mean(finite_cos):.4f}, "
          f"median SA = {np.median(finite_sa):.4f} (n={len(finite_cos)})")

    del model_sim
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- Task 5: Retention Time (iRT) Prediction (Config III) ----------------
    t0 = time.perf_counter()
    model_rt = UltraProtProperty(med_config=med_cfg)
    CheckpointLoader.load_model_only(str(args.weights_dir / "ultraprot_rt.pt"), model_rt, strict=True)
    model_rt = model_rt.to(device).eval().requires_grad_(False)
    rt_params = sum(p.numel() for p in set(model_rt.parameters()))

    all_unique_peps = sorted({s["true_seq"] for s in spectra} | {c["peptide"] for c in candidate_pool})
    with torch.inference_mode():
        u_ids, u_mask = encode_token_batch(all_unique_peps, device)
        rt_scaled = model_rt(u_ids, u_mask, charge=None)["property_pred"].float().cpu().numpy()
    rt_map = {p: float(IRT_MEAN + IRT_STD * y) for p, y in zip(all_unique_peps, rt_scaled)}

    obs_rts = np.asarray([s["rt_seconds"] for s in spectra], dtype=np.float64)
    pred_irts = np.asarray([rt_map[s["true_seq"]] for s in spectra], dtype=np.float64)
    rt_pearson = float(pearsonr(pred_irts, obs_rts)[0])
    rt_spearman = float(spearmanr(pred_irts, obs_rts)[0])
    timings["task5_rt_sec"] = round(time.perf_counter() - t0, 3)
    print(f"[Task 5] iRT Prediction: Pearson r = {rt_pearson:.4f}, Spearman rho = {rt_spearman:.4f}")

    del model_rt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- Task 6: Collision Cross-Section (CCS) Prediction (Config IV) ----------------
    t0 = time.perf_counter()
    model_ccs = UltraProtProperty(med_config=med_cfg)
    CheckpointLoader.load_model_only(str(args.weights_dir / "ultraprot_ccs.pt"), model_ccs, strict=True)
    model_ccs = model_ccs.to(device).eval().requires_grad_(False)
    ccs_params = sum(p.numel() for p in set(model_ccs.parameters()))

    with torch.inference_mode():
        s_ids, s_mask = encode_token_batch([s["true_seq"] for s in spectra], device)
        s_chg = torch.tensor([s["precursor_charge"] for s in spectra], dtype=torch.long, device=device)
        ccs_scaled = model_ccs(s_ids, s_mask, charge=s_chg)["property_pred"].float().cpu().numpy()
    pred_ccs = CCS_MEAN + CCS_STD * ccs_scaled

    prop_df = pd.DataFrame({
        "spectrum_id": [s["spectrum_id"] for s in spectra],
        "peptide": [s["true_seq"] for s in spectra],
        "charge": [s["precursor_charge"] for s in spectra],
        "observed_rt_seconds": np.round(obs_rts, 2),
        "predicted_irt": np.round(pred_irts, 3),
        "predicted_ccs_angstrom2": np.round(pred_ccs, 2),
        "fragment_cosine": np.round(true_cosines, 4),
    })
    prop_df.to_csv(args.output_dir / "property_predictions.tsv", sep="\t", index=False)
    ccs_by_chg = {
        f"{int(z)}+": round(float(g["predicted_ccs_angstrom2"].mean()), 1)
        for z, g in prop_df.groupby("charge")
    }
    timings["task6_ccs_sec"] = round(time.perf_counter() - t0, 3)
    print(f"[Task 6] CCS Prediction (A^2): range = [{pred_ccs.min():.1f}, {pred_ccs.max():.1f}], mean by charge = {ccs_by_chg}")

    del model_ccs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- Task 7: UltraProt+ Evidence + Run-Adaptive Rescoring ----------------
    t0 = time.perf_counter()
    for c in candidate_pool:
        s = spectra[c["spectrum_idx"]]
        pf = compute_physical_features(c["peptide"], s, tol=0.02)
        c.update(pf)
        c["predicted_irt"] = rt_map[c["peptide"]]
        c["observed_rt_seconds"] = s["rt_seconds"]

    pool_df = pd.DataFrame(candidate_pool)

    # Per-run consensus anchors (strictly unique top-1 agreement on native_score & tf_mean_logp)
    anchor_x, anchor_y = [], []
    for _, grp in pool_df.groupby("spectrum_id", sort=False):
        ok = np.isfinite(grp["native_score"]) & np.isfinite(grp["tf_mean_logp"])
        g = grp.loc[ok]
        if len(g) < 2:
            continue
        rm = g["native_score"].max()
        tm = g["tf_mean_logp"].max()
        rw = g.index[g["native_score"] == rm]
        tw = g.index[g["tf_mean_logp"] == tm]
        if len(rw) == 1 and len(tw) == 1 and rw[0] == tw[0]:
            row = g.loc[rw[0]]
            anchor_x.append(float(row["predicted_irt"]))
            anchor_y.append(float(row["observed_rt_seconds"]))

    cal = huber_rt_calibrate(np.asarray(anchor_x), np.asarray(anchor_y))
    if cal is not None:
        slope, intercept = cal
        pool_df["rt_error"] = np.abs((slope * pool_df["predicted_irt"] + intercept) - pool_df["observed_rt_seconds"])
        true_rt_med_err = float(np.median(np.abs((slope * pred_irts + intercept) - obs_rts)))
    else:
        slope = intercept = float("nan")
        pool_df["rt_error"] = float("nan")
        true_rt_med_err = float("nan")

    # Separate identity-blind evidence from target/decoy sidecar!
    ev_cols = ["candidate_id", "source_run", "spectrum_id", "peptide", *COMMON_FEATURES]
    evidence_df = pool_df[ev_cols].copy()
    sidecar_df = pool_df[["candidate_id", "spectrum_id", "peptide", "is_decoy"]].copy()
    sidecar_df["true_seq"] = [spectra[i]["true_seq"] for i in pool_df["spectrum_idx"]]

    ev_path = args.output_dir / "ultraprot_plus_evidence.tsv"
    id_path = args.output_dir / "ultraprot_plus_identities.tsv"
    evidence_df.to_csv(ev_path, sep="\t", index=False)
    sidecar_df.to_csv(id_path, sep="\t", index=False)

    rescore_info: dict = {
        "n_candidates": int(len(evidence_df)),
        "n_rt_consensus_anchors": int(len(anchor_x)),
        "rt_huber_median_abs_err_sec": round(true_rt_med_err, 2) if math.isfinite(true_rt_med_err) else None,
    }
    try:
        rescored_df, run_summaries = rescore_runs(evidence_df)
        rescored_df.to_csv(args.output_dir / "ultraprot_plus_rescored.tsv", sep="\t", index=False)
        merged = rescored_df.merge(sidecar_df[["candidate_id", "is_decoy", "true_seq"]], on="candidate_id", how="left")
        nat_win = select_top_psm_per_spectrum(merged, "native_score")
        up_win = select_top_psm_per_spectrum(merged, "ultraprot_plus_score")
        nat_win["q_value"] = compute_tdc_qvalues(nat_win["native_score"], nat_win["is_decoy"])
        up_win["q_value"] = compute_tdc_qvalues(up_win["ultraprot_plus_score"], up_win["is_decoy"])
        up_hits = int(sum(normalize_il(p) == normalize_il(t) for p, t in zip(up_win["peptide"], up_win["true_seq"])))
        nat_targets = int((~nat_win["is_decoy"]).sum())
        up_targets = int((~up_win["is_decoy"]).sum())
        rescore_info.update({
            "catboost_executed": True,
            "run_summary": run_summaries[0],
            "native_top1_target_psms": nat_targets,
            "ultraprot_plus_top1_target_psms": up_targets,
            "ultraprot_plus_top1_exact_il_hits": up_hits,
        })
        print(f"[Task 7] UltraProt+ CatBoost Rescoring: consensus={run_summaries[0]['n_consensus_spectra']}/{len(spectra)}, "
              f"top-1 exact I/L = {up_hits}/{len(spectra)} (target winners: {nat_targets} -> {up_targets})")
    except ImportError:
        rescore_info["catboost_executed"] = False
        rescore_info["note"] = (
            "catboost not installed in active environment; identity-blind 9-feature evidence saved. "
            "Run: python -m src.inference.ultraprot_plus rescore "
            f"--evidence {ev_path} --output {args.output_dir / 'ultraprot_plus_rescored.tsv'}"
        )
        print(f"[Task 7] UltraProt+ 9-feature evidence saved ({len(evidence_df)} rows, "
              f"{len(anchor_x)} RT consensus anchors, Huber median RT residual = {true_rt_med_err:.1f}s). "
              "Install catboost==1.2.10 to run within-RAW rescoring.")

    timings["task7_ultraprot_plus_sec"] = round(time.perf_counter() - t0, 3)
    timings["total_wall_sec"] = round(time.perf_counter() - t_total, 3)

    summary = {
        "device": str(device),
        "gpu_name": device_label(device),
        "n_spectra": len(spectra),
        "n_library_peptides": len(db_entries),
        "active_unique_parameters": {
            "config_i_pretrain_core": pre_params,
            "config_ii_intensity": sim_params,
            "config_iii_rt": rt_params,
            "config_iv_ccs": ccs_params,
        },
        "task1_database_search": {
            "mass_window_ppm": args.mass_tol_ppm,
            "mass_window_top1_hits": mass_win_hits,
            "mass_window_top1_recall": round(mass_win_hits / len(spectra), 4),
            "full_library_top1_hits": full_lib_hits,
            "full_library_top1_recall": round(full_lib_hits / len(spectra), 4),
        },
        "task2_denovo_sequencing": {
            "beams": args.beams,
            "mass_tolerance_da": 0.5,
            "exact_il_hits": exact_il,
            "exact_il_recall": round(exact_il / len(spectra), 4),
        },
        "task3_spectral_clustering": {
            "n_clusters": n_true_clusters,
            "purity": round(purity, 4),
            "adjusted_rand_index": round(ari, 4),
            "mean_intra_peptide_cosine": round(float(np.mean(intra)), 4),
            "mean_inter_peptide_cosine": round(float(np.mean(inter)), 4),
        },
        "task4_fragment_intensity": {
            "output_dim": 882,
            "median_cosine": round(float(np.median(finite_cos)), 4),
            "mean_cosine": round(float(np.mean(finite_cos)), 4),
            "median_spectral_angle": round(float(np.median(finite_sa)), 4),
            "n_evaluated": len(finite_cos),
        },
        "task5_rt_prediction": {
            "pearson_r": round(rt_pearson, 4),
            "spearman_rho": round(rt_spearman, 4),
            "huber_calibrated_median_abs_err_sec": round(true_rt_med_err, 2) if math.isfinite(true_rt_med_err) else None,
        },
        "task6_ccs_prediction": {
            "min_angstrom2": round(float(pred_ccs.min()), 2),
            "max_angstrom2": round(float(pred_ccs.max()), 2),
            "mean_by_charge_angstrom2": ccs_by_chg,
        },
        "task7_ultraprot_plus": rescore_info,
        "timings_sec": timings,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE] All tasks finished in {timings['total_wall_sec']:.2f}s -> {args.output_dir}")


if __name__ == "__main__":
    main()
