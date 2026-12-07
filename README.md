# π-UltraProt (UltraProt)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging_Face-Weights-ffd21e.svg)](https://huggingface.co/PanLiu/UltraProt)

Official source code, pretrained checkpoints, and runnable demo for **π-UltraProt** (*UltraProt*), a **266-million-parameter** multimodal foundation model for tandem mass spectrometry (MS/MS) proteomics, together with **UltraProt+**, its identity-blind, run-adaptive candidate rescoring framework.

## Overview

π-UltraProt unifies tandem mass spectrum representation learning, autoregressive peptide sequence modeling, and peak-level fragment annotation over **136,151,040 annotated PSMs** (`2,134,713` distinct peptide backbones) across five public collections (MassIVE-KB v.2, IPX0000937001, and ProteomeTools PXD004732, PXD010595, PXD021013). A pretrained core (**Configuration I**) and three task-adapted heads (**Configurations II–IV**) support:

1. **Contrastive database search** — 512-dimensional L2-normalized spectrum–peptide embeddings for fast retrieval (`FAISS`-compatible).
2. ***De novo* peptide sequencing** — causal cross-attention decoder with precursor-mass-constrained beam search (`beam = 5`).
3. **Unsupervised spectral clustering** — hierarchical clustering in the shared 512-dimensional embedding space (and EMD clustering utilities under `src/inference/emd_clustering/`).
4. **Fragment-ion intensity prediction** (**Configuration II**) — residual intensity predictor conditioned on precursor *m/z*, charge, activation type, and normalized collision energy (NCE).
5. **Retention time (iRT) prediction** (**Configuration III**) — sequence-based attention-pooled regression (`mean = 55.939142`, `std = 43.670212` iRT).
6. **Collision cross-section (CCS) prediction** (**Configuration IV**) — charge-conditioned regression (`mean = 475.545205`, `std = 109.083740` Å²).
7. **UltraProt+ run-adaptive rescoring** — deterministic within-RAW CatBoost consensus rescoring (`Algorithm S1`) integrating nine frozen evidence features (and binary missingness indicators) with candidate-pool softmax null competition, without using target/decoy labels during adaptation.

---

## Repository Structure

```text
UltraProt/
├── README.md
├── LICENSE                          # MIT License
├── pyproject.toml                   # Package metadata and optional extras
├── requirements.txt                 # Tested Python dependencies
├── scripts/
│   ├── download_weights.py          # Download & SHA-256 verify weights from Hugging Face Hub
│   ├── export_weights.py            # Export slim inference .pt weights from Lightning .ckpt
│   ├── run_demo.py                  # End-to-end demo across all core tasks + UltraProt+
│   └── run_demo.sh                  # One-command wrapper for run_demo.py
├── examples/
│   ├── README.md                    # Provenance of bundled MSV000079801 IgG1 subset
│   ├── demo_igg1_trypsin.mgf        # 45 public human IgG1 heavy-chain trypsin MS/MS spectra (105 KB)
│   ├── demo_peptides.tsv            # Unique (peptide, charge) rows with observed RT
│   ├── demo_database.fasta          # 40 targets + 120 isobaric reversed/shuffled decoys
│   └── expected_output/             # Reference outputs verified on NVIDIA A800-SXM4-80GB
└── src/
    ├── configs/                     # Hydra YAML configs (model, datasets, general, train)
    ├── datasets/                    # MGF, Parquet, RT/CCS, and theoretical ion datasets
    ├── models/                      # UltraProt, UltraProtSimu, UltraProtProperty, MassEncoder, MED BERT
    ├── train/                       # PyTorch Lightning training modules (pretrain & fine-tuning)
    ├── inference/
    │   ├── database_search/         # Index builder & FAISS/cosine searcher
    │   ├── emd_clustering/          # Spectral embedding & EMD clustering pipeline
    │   ├── property_prediction/     # RT & CCS prediction utilities
    │   ├── spectrum_simulation/     # Fragment-ion intensity simulation utilities
    │   └── ultraprot_plus/          # Unified evidence inference & Algorithm S1 CatBoost rescoring
    ├── main/                        # CLI entry points (train & inference)
    └── utils/                       # CheckpointLoader, constants, losses, mass-constrained decoding
```

---

## System Requirements

### Software & Tested Environment

- **Operating System:** Linux (x86_64). CPU inference is also supported on macOS/Linux.
- **Python:** `3.9+` (tested on `Python 3.9.19`).
- **Core libraries (tested versions):** `torch 2.8.0+cu128`, `pytorch-lightning 2.5.5`, `transformers 4.57.1`, `numpy 1.23.5`, `scipy 1.10.1`, `pandas 2.3.3`, `scikit-learn 1.6.1`, `pyteomics`, `hydra-core 1.3.2`, `omegaconf 2.3.0`, `pyarrow 21.0.0`, `h5py 3.8.0`, `peft 0.17.1`, `safetensors 0.6.2`, `huggingface-hub 0.36.0`, `catboost 1.2.10` *(rescoring also verified on `catboost 1.2.8`)*, `polars >= 1.0.0` *(optional parquet bundle CLI)*.

### Hardware Requirements

- **Inference / Demo:** Single CUDA GPU with `>= 8 GB` VRAM (tested on `NVIDIA A800-SXM4-80GB`; peak GPU memory `< 3 GB` for the demo) and `>= 16 GB` RAM. CPU execution is supported via `--device cpu`.
- **Disk Space:** `~2.1 GB` for all four float32 inference checkpoints.
- **Large-Scale Pretraining:** Multi-GPU Linux node (e.g., `8 × 80 GB` A800/A100 GPUs) with `bfloat16` mixed precision.

---

## Installation

Typical installation takes **3–5 minutes** with standard broadband access:

```bash
git clone https://github.com/AIMS-Lab-HKUSTGZ/UltraProt.git
cd UltraProt

conda create -n ultraprot python=3.10 -y
conda activate ultraprot

# Install PyTorch matching your CUDA toolkit (see https://pytorch.org/get-started/locally/)
pip install -r requirements.txt

# Optional: fast vector retrieval for proteome-scale FASTA indices
pip install faiss-cpu
```

---

## Pretrained Weights

All four official checkpoints are released as **float32** inference archives (`torch.load(..., weights_only=True)` compatible, **2.10 GB** total) on Hugging Face Hub ([`PanLiu/UltraProt`](https://huggingface.co/PanLiu/UltraProt)):

| File | Paper Config | Tasks | Parameters | Size | SHA-256 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `ultraprot_pretrain.pt` | Configuration I | Database search, *de novo*, spectral clustering, teacher forcing | 265,641,252 | 1.06 GB | `5256ca459e2ea9b45bc82faddfa73eb7374c1e63452dd1522f11329e0c2a846e` |
| `ultraprot_intensity.pt` | Configuration II | Fragment-ion intensity prediction | 86,842,867 | 347.5 MB | `9703fa2638342e47b957341d87dfea2c947815d778fd2014ab38034826ec2a3d` |
| `ultraprot_rt.pt` | Configuration III | Retention time (`iRT`) prediction | 86,352,386 | 345.5 MB | `4183d78f9a20b14881491c9ffb785961201c1c58e4f4b2f1a4e118f7a4f86c86` |
| `ultraprot_ccs.pt` | Configuration IV | Collision cross-section (`Å²`) prediction | 86,352,386 | 345.5 MB | `cbc7312ef17788732f47a3b26372623b0d7fa90726f7675a848b64ff27daf3f8` |

Download and verify all four checkpoints automatically:

```bash
python scripts/download_weights.py --repo-id PanLiu/UltraProt --output-dir weights
```

`CheckpointLoader.load_model_only` (`src/utils/ckpt_loader.py`) supports the released `.pt` archives, PyTorch Lightning `.ckpt` training checkpoints, and plain PyTorch `state_dict` files.

---

## Quickstart Demo (~15 s on a Single GPU)

Run all six core tasks plus UltraProt+ rescoring on the bundled **45-spectrum human IgG1 heavy-chain trypsin subset** (`MSV000079801`, `examples/demo_igg1_trypsin.mgf`, `105 KB`; library of `40` targets + `120` isobaric decoys):

```bash
bash scripts/run_demo.sh weights outputs/demo_run
```

If `catboost` is installed in a separate environment, execute the rescoring step directly on the exported evidence table:

```bash
python -m src.inference.ultraprot_plus rescore \
  --evidence outputs/demo_run/ultraprot_plus_evidence.tsv \
  --output outputs/demo_run/ultraprot_plus_rescored.tsv \
  --summary-json outputs/demo_run/ultraprot_plus_rescore_summary.json
```

### Expected Demo Output (`NVIDIA A800-SXM4-80GB`)

Reference outputs are stored in [`examples/expected_output/`](examples/expected_output/). Total end-to-end GPU runtime (including loading all 4 checkpoints): **16.2 s**.

| Task | Model | Verified Result on 45-Spectrum IgG1 Demo | Stage Time |
| :--- | :--- | :--- | ---: |
| **1. Contrastive database search** | Config I | Top-1 exact I/L = **44 / 45 (97.8%)** | 0.30 s |
| **2. Mass-constrained *de novo* (`beam=5`)** | Config I | Top-1 exact I/L = **42 / 45 (93.3%)** | 2.92 s |
| **3. Spectral clustering (`k=20`, average linkage)** | Config I | Purity = **0.933**, ARI = **0.871** *(intra cos **0.942** vs inter **0.036**)* | 0.01 s |
| **4. Fragment-ion intensity prediction** | Config II | Median cosine = **0.8971** *(mean **0.8507**)*, median SA = **0.7088** *(`n=44`)* | 1.44 s |
| **5. Retention time (`iRT`) prediction** | Config III | Pearson *r* = **0.9534**, Spearman *ρ* = **0.9512** *(median residual **73.8 s**)* | 1.31 s |
| **6. Collision cross-section (`CCS`) prediction** | Config IV | Range **322.0–731.2 Å²** *(`2+` **372.4**, `3+` **514.0**, `4+` **658.5** Å²)* | 2.65 s |
| **7. UltraProt+ rescoring (`Algorithm S1`)** | Config I–III + CatBoost | `43/45` consensus spectra (`43` pos / `221` neg); top-1 **44/45 → 45/45 (100.0%)** | 0.39 s *(incl. TF)* |

Outputs saved to `outputs/demo_run/`: `summary.json`, `database_search_top1.tsv`, `denovo_predictions.tsv`, `clustering_assignments.tsv`, `property_predictions.tsv`, `ultraprot_plus_evidence.tsv`, `ultraprot_plus_identities.tsv`, and `ultraprot_plus_rescored.tsv`.

---

## Running on Custom Data

All Hydra entry points resolve paths relative to `PROJECT_ROOT` (defaulting to `.`). Invoke commands from the repository root.

### 1. Database Indexing & Contrastive Search
```bash
python -m src.main.inference.search.build_database \
  --config-path src/configs \
  general=build_database datasets=retrieval_build_database \
  datasets.target_database="['path/to/library.fasta']" \
  datasets.database_dir="outputs/my_db"

python -m src.main.inference.search.search \
  --config-path src/configs \
  general=retrieval datasets=retrieval_search \
  datasets.data_dir="['path/to/spectra.mgf']" \
  datasets.database_dir="outputs/my_db"
```

### 2. Mass-Constrained *De Novo* Sequencing
```bash
python -m src.main.inference.denovo.denovo \
  --config-path src/configs \
  general=denovo datasets=denovo \
  datasets.test_paths="['path/to/spectra.mgf']" \
  datasets.beams=5 general.mass_infer=true
```
*(Keep `num_workers=0` on small MGF files for deterministic `IterableDataset` iteration.)*

### 3. Fragment-Ion Intensity, RT, and CCS Prediction
```bash
# Fragment-ion intensity simulation (Configuration II)
python -m src.main.inference.simulation.simulation \
  --config-path src/configs \
  general=simulation datasets=simulation \
  general.load_weights=weights/ultraprot_intensity.pt \
  datasets.test_paths="['path/to/peptides.csv']"

# Retention time / CCS prediction (Configurations III & IV)
python -m src.main.inference.meta.metapredict \
  --config-path src/configs \
  general=property datasets=property \
  datasets.task=rt general.load_weights=weights/ultraprot_rt.pt \
  datasets.test_path="path/to/peptides.csv"
```

### 4. UltraProt+ Unified Inference & Rescoring
See [`src/inference/ultraprot_plus/README.md`](src/inference/ultraprot_plus/README.md) for the `ultraprot-plus-input-v1` schema, teacher-forcing CLI, and Python API (`rescore_runs`, `softmax_null_competition`, `select_top_psm_per_spectrum`, `compute_tdc_qvalues`, `compute_peptide_qvalues`).

### 5. Training & Fine-Tuning
- **Configuration I (Pretraining):** `src/main/train/pretrain.py` (`datasets=pretrain train=pretrain`)
- **Configuration II (Fragment intensity):** `src/main/train/simulation_finetune.py` (`general=finetune datasets=simulation train=simulation_finetune`)
- **Configurations III & IV (RT / CCS):** `src/main/train/property_finetune.py` (`datasets=property train=property_finetune`)
- **Additional fine-tuning scripts:** `src/main/train/finetune.py`, `src/main/train/contra_finetune.py`, `src/main/train/denovo_finetune.py`

#### Configuration II training inputs

Run the Lightning fine-tuning entry point from the project root with the pretrained weights and preprocessed Parquet files listed in [simulation.yaml](src/configs/datasets/simulation.yaml).

```bash
python -m src.main.train.simulation_finetune \
  general=finetune datasets=simulation train=simulation_finetune \
  general.resume=weights/ultraprot_pretrain.pt general.gpus=2
```

Use the following Parquet fields for training and validation. If present, `label_schema_version` must be `ultraprot_by882_v2_noloss_fixedCAM`.

| Field | Format |
|---|---|
| `peptide_tokens` and `sequence`, or `modified_sequence` | Residue tokens with an optional N-terminal modification, or the corresponding modified sequence. Omit padding and special tokens. |
| `precursor_mz`, `precursor_charge`, `activation_type` | Precursor mass-to-charge ratio, integer charge and activation type. |
| `collision_energy_value` and `collision_energy_unit`, or `NCE` | Use `NCE` for percentages or `NCE_fraction` for fractions in the unit field. The standalone `NCE` column is a fraction. The default is 0.25. |
| `theo_intensity_array` | 882 nonnegative intensities, L2-normalized for spectra with measured signal. Set excluded positions to zero. |
| `valid_ion_mask` | 882 booleans marking the ion positions eligible for supervision. |

Both vectors are flattened in order of charge (1–3), neutral loss (none, water, ammonia), ion series (b, y), and position (1–49). Only no-loss positions below the peptide length and at or below the precursor charge are eligible. Preserve any further exclusions from preprocessing. An eligible ion without a matched peak has zero intensity and a **true** mask entry.

The loss applies the same mask to both vectors in FP32, floors the norms at `1e-8`, and clips the cosine to `[−1 + 1e-6, 1 − 1e-6]` before computing the angular loss. Spectra with no measured signal are excluded from the mean. The released weights correspond to step 145,000 of a 200,000-step run. The example is a fine-tuning workflow with a configurable step budget.

Run the mask and gradient tests with `python -m unittest discover -s tests -v`.

### 6. Exporting Inference Weights from Lightning Checkpoints
```bash
python scripts/export_weights.py \
  --task pretrain \
  --input path/to/training_checkpoint.ckpt \
  --output weights/ultraprot_pretrain.pt
```

---

## Data Provenance & Citation

All training and evaluation datasets are publicly available (see the manuscript *Data availability* section): `MassIVE-KB v.2`, `IPX0000937001`, `PXD004732`, `PXD010595`, `PXD021013`, `PXD019086`, `MSV000081382`, `MSV000079801`, `PXD000498`, `PXD001364`, `PXD001468`, `PXD012708`, `PXD028248`, `PXD028735`, `PXD006109`, `PXD003868`, `MSV000090982`, `PXD013233`, `PXD039667`, `PXD040913`, `PXD030728`, `PXD056426`, and `PXD011821`.

If you use π-UltraProt or UltraProt+ in your research, please cite:

```bibtex
@article{liu2026ultraprot,
  title   = {$\pi$-UltraProt: a multimodal foundation model with run-adaptive rescoring for proteomics mass spectrometry},
  author  = {Liu, Pan and Ling, Tianze and Li, Yifan and Wang, Zikun and Xu, Chenming and Zhong, Yunhua and Zhou, Jingbo and Chen, Shaorong and Zhang, Lecheng and Du, Yixuan and Hu, Bozhen and Yuan, Zhiyuan and Li, Yuqiang and He, Fuchu and Li, Stan Z. and Chang, Cheng and Xia, Jun},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/AIMS-Lab-HKUSTGZ/UltraProt}
}
```

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
