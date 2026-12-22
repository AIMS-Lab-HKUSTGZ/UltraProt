"""Common frozen evidence providers; no labels, beam agreement, or task priors."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from .schema import COMMON_FEATURES, EVIDENCE_VERSION, load_bundle, sha256
from .teacher_forcing import tokenize_candidate

PROTON = 1.007276467
WATER = 18.0105647
AA_MASSES = dict(zip("ACDEFGHIKLMNPQRSTVWY", [71.037114,103.009185,115.026943,129.042593,
    147.068414,57.021464,137.058912,113.084064,128.094963,113.084064,131.040485,
    114.042927,97.052764,128.058578,156.101111,87.032028,101.047670,99.068414,186.079313,163.063329]))
MODS = {"(acetyl)": 42.010565, "(carbamyl)": 43.005814, "(-nh3)": -17.026549}


def mass_list(peptide: str, chemistry: str) -> list[float]:
    """Explicit physical chemistry, including free C; no unknown-token fallback."""
    peptide = re.sub(r"C\[\+57\.02146\d*\]", "C(carbamidomethyl)", peptide)
    peptide = re.sub(r"M\[\+15\.99491\d*\]", "M(ox)", peptide)
    shift = 0.
    while peptide.startswith("("):
        token = next((m for m in MODS if peptide.startswith(m)), None)
        if token is None:
            raise ValueError("Unsupported terminal chemistry")
        shift += MODS[token]
        peptide = peptide[len(token):]
    masses, pos = [], 0
    for m in re.finditer(r"([A-Z])(?:\(([^)]*)\)|\[([+-]?\d+(?:\.\d+)?)\])?", peptide):
        if m.start() != pos or m[1] not in AA_MASSES:
            raise ValueError("Unsupported residue chemistry")
        value = AA_MASSES[m[1]]
        if m[2]:
            delta = {"carbamidomethyl":57.021464, "ox":15.994915, "deamide":.984016}.get(m[2])
            if delta is None: raise ValueError("Unsupported residue modification")
            value += delta
        elif m[3]:
            value += float(m[3])
        elif m[1] == "C" and chemistry == "carbamidomethyl":
            value += 57.021464
        masses.append(value)
        pos = m.end()
    if pos != len(peptide) or len(masses) < 2:
        raise ValueError("Incomplete physical peptide parse")
    masses[0] += shift
    return masses


def nearest(mz: np.ndarray, targets: np.ndarray, tolerance: float):
    if not len(mz):
        return np.zeros(len(targets), dtype=int), np.full(len(targets), np.inf), np.zeros(len(targets), dtype=bool)
    right = np.searchsorted(mz, targets).clip(0, len(mz)-1)
    left = (right-1).clip(0, len(mz)-1)
    choose_left = np.abs(mz[left]-targets) <= np.abs(mz[right]-targets)
    indices = np.where(choose_left, left, right)
    errors = np.abs(mz[indices]-targets)
    return indices, errors, (errors <= tolerance) & (targets > 0)


def physical_features(peptide: str, chemistry: str, spectrum: dict, tolerance: float) -> dict:
    masses = mass_list(peptide, chemistry)
    prefix, total = np.cumsum(masses)[:-1], sum(masses)
    z = int(spectrum["precursor_charge"])
    ions = np.concatenate([arr for charge in range(1, min(2,z)+1)
                           for arr in [(prefix+charge*PROTON)/charge,
                                       (total-prefix+WATER+charge*PROTON)/charge]])
    mz, intensity = np.asarray(spectrum["mz_array"]), np.asarray(spectrum["intensity_array"])
    positive=intensity>0; mz,intensity=mz[positive],intensity[positive]
    order = np.argsort(mz); mz, intensity = mz[order], intensity[order]
    indices, errors, good = nearest(mz, ions, tolerance)
    cleavage = np.tile(np.arange(len(prefix)), 2*min(2,z))
    theoretical = total + WATER
    observed = z * (float(spectrum["precursor_mz"])-PROTON)
    ppm = min(((observed-i*1.0033548378-theoretical)/theoretical*1e6 for i in (0,1,2)), key=abs)
    return {"precursor_error": abs(ppm), "fragment_coverage": len(np.unique(cleavage[good]))/len(prefix),
        "matched_intensity": float(intensity[np.unique(indices[good])].sum()/max(float(intensity.sum()),1e-12)),
        "matched_ions": int(good.sum()), "fragment_error": float(np.median(errors[good])) if good.any() else None}


def spectral_cosine(spectrum: dict, coordinates: np.ndarray, predicted: np.ndarray, tolerance: float) -> float | None:
    mz, intensity = np.asarray(spectrum["mz_array"]), np.asarray(spectrum["intensity_array"])
    positive=intensity>0; mz,intensity=mz[positive],intensity[positive]
    order = np.argsort(mz); mz, intensity = mz[order], intensity[order]
    valid = np.isfinite(coordinates) & (coordinates >= 50.) & (coordinates <= 2000.)
    if not valid.any() or not len(mz): return None
    indices, _, matched = nearest(mz, coordinates[valid], tolerance)
    observed = np.where(matched, intensity[indices], 0.)
    pred = predicted[valid].astype(float)
    norm = np.linalg.norm(observed)*np.linalg.norm(pred)
    return float(np.dot(observed,pred)/norm) if norm > 0 else None


def rt_calibrate(frame: pl.DataFrame, source_map: pl.DataFrame) -> tuple[list, list]:
    """Per-run Huber affine calibration on native/TF consensus, without RT selection."""
    keys = source_map.select("candidate_id", "source_run")
    if keys["candidate_id"].n_unique() != keys.height: raise ValueError("Duplicate source candidate keys")
    f = frame.join(keys, on="candidate_id", how="left", maintain_order="left").with_row_index("_position")
    if f["source_run"].null_count(): raise ValueError("Absent run mapping")
    result = [None]*f.height
    calibrations = []
    for run in f["source_run"].unique().sort().to_list():
        part = f.filter(pl.col("source_run")==run)
        winners = {}
        for metric in ["native_score", "tf_mean_logp"]:
            fin = part.filter(pl.col(metric).is_finite())
            top = fin.filter(pl.col(metric) == pl.col(metric).max().over("spectrum_id"))
            uniq = top.filter(pl.len().over("spectrum_id") == 1)
            winners[metric] = {row["spectrum_id"]: row["peptide"] for row in uniq.iter_rows(named=True)}
        native = part.filter(pl.col("native_score").is_finite()).sort(["spectrum_id","native_score","peptide"],descending=[False,True,False]).unique(
            subset="spectrum_id",keep="first",maintain_order=True)
        anchors = [r for r in native.iter_rows(named=True) if
            winners["native_score"].get(r["spectrum_id"])==r["peptide"] and
            winners["tf_mean_logp"].get(r["spectrum_id"])==r["peptide"] and
            r["rt_prediction"] is not None and r["observed_rt_seconds"] is not None and
            np.isfinite(r["rt_prediction"]) and np.isfinite(r["observed_rt_seconds"])]
        record = {"source_run": run, "anchors": len(anchors), "minimum_anchors": 8,
                  "selection": "same-peptide native/TF top1 consensus; no RT, identity, q, agreement, or HLA filtering"}
        if len(anchors) < 8:
            calibrations.append({**record,"status":"insufficient_consensus_anchors"}); continue
        x=np.array([r["rt_prediction"] for r in anchors]); y=np.array([r["observed_rt_seconds"] for r in anchors])
        center=float(np.median(x)); scale=float(np.std(x))
        if scale < 1e-8:
            calibrations.append({**record,"status":"constant_RT_predictions"});continue
        design=np.column_stack([(x-center)/scale,np.ones(len(x))])
        coef=np.linalg.lstsq(design,y,rcond=None)[0]
        for _ in range(12):
            residual=design@coef-y
            sigma=max(float(np.median(np.abs(residual-np.median(residual))))*1.4826,1.)
            weight=np.minimum(1.,1.345*sigma/np.maximum(np.abs(residual),1e-8))
            coef=np.linalg.lstsq(design*np.sqrt(weight[:,None]),y*np.sqrt(weight),rcond=None)[0]
        if not np.isfinite(coef).all() or coef[0] <= 0:
            calibrations.append({**record,"status":"nonpositive_or_invalid_RT_mapping"});continue
        for r in part.iter_rows(named=True):
            if r["rt_prediction"] is not None and r["observed_rt_seconds"] is not None:
                residual=abs((r["rt_prediction"]-center)/scale*coef[0]+coef[1]-r["observed_rt_seconds"])
                if math.isfinite(residual): result[r["_position"]]=residual
        # A held-out peptide diagnostic does not tune or select the input mapping.
        hold=np.array([int(hashlib.sha256(r["peptide"].replace("I","L").encode()).hexdigest()[:8],16)%3==0 for r in anchors])
        diagnostic={}
        if hold.sum()>=3 and (~hold).sum()>=5:
            c=np.linalg.lstsq(design[~hold],y[~hold],rcond=None)[0]
            diagnostic={"heldout_peptide_median_abs_seconds":float(np.median(np.abs(design[hold]@c-y[hold]))),
                        "heldout_anchor_count":int(hold.sum())}
        calibrations.append({**record,"status":"calibrated_seconds", "x_center":center,"x_scale":scale,
                             "slope_standardized":float(coef[0]),"intercept_seconds":float(coef[1]),**diagnostic})
    return result,calibrations


def load_weights(model, path: Path):
    from src.utils.ckpt_loader import CheckpointLoader
    CheckpointLoader.load_model_only(str(path), model, model_key="model", strict=True)
    return model.eval().requires_grad_(False)


class FrozenEvidenceModels:
    def __init__(self, base_model, rt_checkpoint: Path, simulation_checkpoint: Path, vocabulary, device="cuda:0"):
        from src.models.ultraprot_property import UltraProtProperty
        from src.models.ultraprot_simu import UltraProtSimu
        self.device=torch.device(device);self.vocabulary=vocabulary
        # Separate encoders: loading either fine-tuned predictor must not overwrite
        # the frozen main model's shared peptide encoder.
        self.rt=load_weights(UltraProtProperty(base_model=SimpleNamespace(pep_encoder=copy.deepcopy(base_model.pep_encoder))),rt_checkpoint).to(device)
        self.sim=load_weights(UltraProtSimu(base_model=SimpleNamespace(pep_encoder=copy.deepcopy(base_model.pep_encoder)),
            max_len=50,max_by_charge=3),simulation_checkpoint).to(device)
        self.hashes={"rt_checkpoint":sha256(rt_checkpoint),"simulation_checkpoint":sha256(simulation_checkpoint)}

    def tokens(self, records):
        width=max(len(t.token_ids) for t in records)
        ids=torch.tensor([list(t.token_ids)+[self.vocabulary["[PAD]"]]*(width-len(t.token_ids)) for t in records],dtype=torch.long,device=self.device)
        return ids,ids!=self.vocabulary["[PAD]"]

    @torch.inference_mode()
    def complete(self, manifest: Path, source_map_path: Path, context_path: Path | None,
                 tf_dir: Path, output: Path, batch_size=256) -> dict:
        from src.utils.constants import ACT_TO_IDX
        from src.inference.spectrum_simulation.simulation import compute_backbone_by_coordinates
        if (output/"receipt.json").exists():
            receipt=json.loads((output/"receipt.json").read_text())
            expected_context=sha256(context_path) if context_path is not None and context_path.exists() else None
            expected_code={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py") if not p.name.startswith(".")}
            checks={
                "input_manifest_sha256": sha256(manifest),
                "source_map_sha256": sha256(source_map_path),
                "context_sha256": expected_context,
                "tf_receipt_sha256": sha256(tf_dir/"receipt.json"),
                "model_hashes": self.hashes,
                "code_sha256": expected_code,
            }
            for key, expected in checks.items():
                if receipt.get(key) != expected:
                    raise ValueError(f"Existing evidence cache mismatch for '{key}'; use a new output directory.")
            for name,h in receipt["outputs"].items():
                if sha256(output/name)!=h:raise ValueError("Existing evidence hash changed")
            return receipt
        output.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter()
        _,spectra,candidates=load_bundle(manifest)
        sources=pl.read_parquet(source_map_path,columns=["candidate_id","source_run"])
        tf_receipt=json.loads((tf_dir/"receipt.json").read_text())
        tf=pl.read_parquet(tf_dir/"candidate_evidence.parquet")
        if sha256(tf_dir/"candidate_evidence.parquet")!=tf_receipt["outputs"]["candidate_evidence.parquet"]:
            raise ValueError("TF score hash differs from declared receipt")
        if not tf.select("candidate_id","spectrum_id","peptide").equals(candidates.select("candidate_id","spectrum_id","peptide")):
            raise ValueError("TF candidate rows differ from input")
        spec={r["spectrum_id"]:r for r in spectra.iter_rows(named=True)}
        analyzers={}
        if context_path is not None and context_path.exists():
            cols=pl.read_parquet_schema(context_path)
            if {"spectrum_id","fragment_analyzer"}<=set(cols):
                analyzers={r["spectrum_id"]:r["fragment_analyzer"] for r in pl.read_parquet(context_path,columns=["spectrum_id","fragment_analyzer"]).iter_rows(named=True)}
        rows=candidates.to_dicts()
        tokenized=[tokenize_candidate(r["peptide"],self.vocabulary,spec[r["spectrum_id"]]["cysteine_mode"]) for r in rows]
        rt_pred=[None]*len(rows);cosines=[None]*len(rows)
        physical=[];meta=[];valid=[]
        for i,r in enumerate(rows):
            s=spec[r["spectrum_id"]];analyzer=str(analyzers.get(r["spectrum_id"]) or "unknown").upper()
            activation=s.get("activation") or "UNK"
            tolerance=.5 if "ITMS" in analyzer or "ION TRAP" in analyzer else .02
            nce=s.get("nce");nce_missing=nce is None or not math.isfinite(float(nce))
            nce=.25 if nce_missing else float(nce)
            if not 0<=nce<=1:raise ValueError("NCE must be a fraction, not raw percent/eV")
            try:p=physical_features(r["peptide"],s["cysteine_mode"],s,tolerance);pstatus="ok"
            except ValueError:
                p={k:None for k in ["precursor_error","fragment_coverage","matched_intensity","matched_ions","fragment_error"]};pstatus="unsupported_chemistry"
            physical.append(p)
            meta.append({"fragment_tolerance_da":tolerance,"analyzer_status": "measured" if analyzer!="UNKNOWN" else "unknown_default_high_resolution_rule",
                         "activation_used":activation,"nce_used":nce,"nce_imputed_training_default":nce_missing,
                         "property_token_status":tokenized[i].status,"physical_status":pstatus,
                         "spectral_status":"not_predicted_unsupported_tokens"})
            if tokenized[i].status=="ok":valid.append(i)
        # RT is sequence-only as in the RT training/inference task (no charge token).
        unique={}
        for i in valid:unique.setdefault(tokenized[i].canonical_peptide,[]).append(i)
        unique_keys=list(unique)
        for first in range(0,len(unique_keys),batch_size):
            keys=unique_keys[first:first+batch_size]
            tok=[tokenized[unique[k][0]] for k in keys];ids,mask=self.tokens(tok)
            values=self.rt(ids,mask,charge=None)["property_pred"].float().cpu().numpy()
            for k,value in zip(keys,values):
                if not math.isfinite(float(value)):raise RuntimeError("Nonfinite RT predictor output")
                for i in unique[k]:rt_pred[i]=float(value)
        # Simulation uses each measured precursor and acquisition context; no
        # sequence-only deduplication silently merges distinct experimental inputs.
        coordinates={}
        vector_dir=output/"predicted_vectors";vector_dir.mkdir(exist_ok=True)
        for first in range(0,len(valid),batch_size):
            indices=valid[first:first+batch_size];tok=[tokenized[i] for i in indices]
            ids,mask=self.tokens(tok)
            precursor=torch.tensor([[spec[rows[i]["spectrum_id"]]["precursor_mz"],spec[rows[i]["spectrum_id"]]["precursor_charge"]] for i in indices],dtype=torch.float32,device=self.device)
            act=torch.tensor([ACT_TO_IDX.get(meta[i]["activation_used"],ACT_TO_IDX["UNK"]) for i in indices],dtype=torch.long,device=self.device)
            nce=torch.tensor([meta[i]["nce_used"] for i in indices],dtype=torch.float32,device=self.device)
            predictions=self.sim(ids,mask,precursor,act,nce)["intensity_predictions"].float().cpu().numpy()
            if not np.isfinite(predictions).all():raise RuntimeError("Nonfinite spectral prediction")
            np.savez_compressed(vector_dir/f"batch_{first:07d}.npz",candidate_indices=np.array(indices),intensities=predictions)
            for j,i in enumerate(indices):
                peptide=tokenized[i].canonical_peptide
                c_key=(peptide,int(spec[rows[i]["spectrum_id"]]["precursor_charge"]),spec[rows[i]["spectrum_id"]]["cysteine_mode"])
                if c_key not in coordinates:
                    try:
                        coordinates[c_key]=compute_backbone_by_coordinates(peptide,max_len=50,max_by_charge=3,precursor_charge=c_key[1],cysteine_mode=c_key[2])
                    except ValueError:
                        coordinates[c_key]=None
                coord=coordinates[c_key]
                if coord is None or len(coord)!=predictions.shape[1]:
                    meta[i]["spectral_status"]="unsupported_coordinate_layout";continue
                cosines[i]=spectral_cosine(spec[rows[i]["spectrum_id"]],np.asarray(coord),predictions[j],meta[i]["fragment_tolerance_da"])
                meta[i]["spectral_status"]="ok" if cosines[i] is not None else "no_matched_signal"
        extra=pl.DataFrame(physical).hstack(pl.DataFrame(meta)).with_columns(
            pl.Series("spectral_cosine",cosines,dtype=pl.Float64),pl.Series("rt_prediction",rt_pred,dtype=pl.Float64),
            pl.Series("observed_rt_seconds",[spec[r["spectrum_id"]].get("rt_seconds") for r in rows],dtype=pl.Float64))
        evidence=tf.hstack(extra)
        source_lookup=dict(zip(sources["candidate_id"].to_list(),sources["source_run"].to_list()))
        run_values=[source_lookup.get(cid) for cid in evidence["candidate_id"].to_list()]
        if any(v is None or (isinstance(v,str) and not v.strip()) for v in run_values):
            raise ValueError("Every candidate_id in candidate_evidence must have a non-null source_run in source_map_path.")
        residuals,calibration=rt_calibrate(evidence,sources)
        evidence=evidence.with_columns(
            pl.Series("source_run",run_values,dtype=pl.Utf8),
            pl.Series("rt_error",residuals,dtype=pl.Float64),
        )
        evidence.write_parquet(output/"candidate_evidence.parquet")
        features=evidence.select([pl.col(k).cast(pl.Float64) for k in COMMON_FEATURES])
        features.write_parquet(output/"features_only.parquet")
        candidates.select("candidate_id","spectrum_id").write_parquet(output/"feature_row_map.parquet")
        (output/"rt_calibration.json").write_text(json.dumps(calibration,indent=2)+"\n")
        coverage={k:{"finite":int(features[k].is_finite().fill_null(False).sum()),"rows":features.height} for k in COMMON_FEATURES}
        receipt={"schema_version":EVIDENCE_VERSION,"status":"COMMON_EVIDENCE_COMPLETE","production_ready":True,
            "pending_providers":[],"common_features":COMMON_FEATURES,"candidate_rows":candidates.height,"spectra":spectra.height,
            "input_manifest_sha256":sha256(manifest),"tf_receipt_sha256":sha256(tf_dir/"receipt.json"),
            "source_map_sha256":sha256(source_map_path),"context_sha256":sha256(context_path) if context_path is not None and context_path.exists() else None,
            "model_hashes":self.hashes,"coverage":coverage,"identity_read":False,"agreement_enabled":False,
            "rt_units":"absolute residual in seconds after per-run native/TF-consensus Huber affine mapping; unsupported calibration explicitly missing",
            "RT_model_input":"strict sequence tokens with EOS, no charge token (RT training task)",
            "matching_rule":"0.5 Da for measured ITMS/iontrap, otherwise 0.02 Da with unknown-analyzer flag; identical across tasks",
            "precursor_isotope_rule":"minimum absolute error over isotope offsets 0,1,2 for every candidate",
            "spectral_vector_mask":"canonical training coordinates; only finite 50<=mz<=2000, padded coordinates excluded from both vectors",
            "nce_policy":"measured normalized NCE when present, otherwise explicitly imputed model training default 0.25",
            "seconds":time.perf_counter()-start,"adaptation_performed":False,"gain_validation_performed":False,
            "outputs":{name:sha256(output/name) for name in ["candidate_evidence.parquet","features_only.parquet","feature_row_map.parquet","rt_calibration.json"]},
            "code_sha256":{p.name:sha256(p) for p in Path(__file__).parent.glob("*.py") if not p.name.startswith(".")}}
        (output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        return receipt
