# UltraProt+ Unified Candidate Evidence Inference & Rescoring

`src/inference/ultraprot_plus/` implements the identity-blind candidate evidence extraction and run-adaptive consensus rescoring workflow (**Algorithm S1**, Supplementary Note 3).

All datasets share the same physical input bundle (`ultraprot-plus-input-v1`), frozen neural predictors (`ultraprot_pretrain.pt`, `ultraprot_intensity.pt`, `ultraprot_rt.pt`), and deterministic within-RAW CatBoost rescorer. Target/decoy labels are strictly withheld throughout evidence generation, pseudo-labeling, classifier fitting, and candidate scoring.

## Modules

- `schema.py` -- Strict schema & SHA-256 manifest validation (`COMMON_FEATURES`, 9 numerical features).
- `adapters.py` -- Column mapping adapters with explicit `cysteine_mode` (`free` or `carbamidomethyl`).
- `teacher_forcing.py` -- Frozen causal decoder next-token log-likelihood (`tf_mean_logp`, including `[EOS]`, excluding `[DEC]`/`[PAD]`).
- `evidence.py` -- Physical fragment-matching features, Config II fragment-intensity cosine similarity, Config III iRT inference, and per-run Huber IRLS affine RT calibration.
- `pipeline.py` -- Batched teacher-forcing inference with SHA-256 receipts.
- `rescoring.py` -- Exact Algorithm S1 within-RAW robust standardization (median / `1.4826 * MAD`, clip `[-6, 6]`, + 9 binary missingness indicators), consensus pseudo-label construction, deterministic CatBoost fitting (`200` depth-3 trees, `lr=0.05`, `l2_leaf_reg=3.0`, `seed=17`, `thread_count=2`), softmax null competition (`S = m - log(1 + sum exp(m))`), and equal-score-block TDC `q`-values (PSM & peptide levels).

## CLI Entry Points

Run from the repository root:

```bash
# 1. Validate an input bundle
python -m src.inference.ultraprot_plus validate --input data/bundle/input_manifest.json

# 2. Compute frozen teacher-forced decoder scores
python -m src.inference.ultraprot_plus teacher-forcing \
  --input data/bundle/input_manifest.json \
  --output outputs/ultraprot_plus_tf \
  --checkpoint weights/ultraprot_pretrain.pt \
  --model-config src/configs/model/model_default.yaml \
  --device cuda:0

# 3. Complete all 9 frozen evidence features (physical, fragment cosine, per-run RT calibration, preserving source_run)
python -m src.inference.ultraprot_plus complete-evidence \
  --input data/bundle/input_manifest.json \
  --source-map data/bundle/source_map.parquet \
  --tf-dir outputs/ultraprot_plus_tf \
  --output outputs/ultraprot_plus_evidence \
  --checkpoint weights/ultraprot_pretrain.pt \
  --rt-checkpoint weights/ultraprot_rt.pt \
  --simulation-checkpoint weights/ultraprot_intensity.pt \
  --model-config src/configs/model/model_default.yaml \
  --device cuda:0

# 4. Within-RAW CatBoost consensus rescoring (Algorithm S1; requires all 9 features and source_run)
python -m src.inference.ultraprot_plus rescore \
  --evidence outputs/ultraprot_plus_evidence/candidate_evidence.parquet \
  --output outputs/ultraprot_plus_rescored.parquet \
  --summary-json outputs/ultraprot_plus_summary.json
```

> **Post-hoc TDC evaluation note:** Because `rescore` outputs are strictly identity-blind (no `is_decoy` column), merge your target/decoy sidecar table before calling `select_top_psm_per_spectrum()` and `compute_tdc_qvalues()`, or pass `decoy_col=None` to `select_top_psm_per_spectrum()` for identity-blind top-1 selection.
