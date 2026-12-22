# π-UltraProt (UltraProt)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging_Face-Weights-ffd21e.svg)](https://huggingface.co/PanLiu/UltraProt)

Official source code, pretrained checkpoints, and runnable demo for **π-UltraProt** (*UltraProt*), a **266-million-parameter** multimodal foundation model for tandem mass spectrometry (MS/MS) proteomics, together with **UltraProt+**, its identity-blind, run-adaptive candidate rescoring framework.

## One-command demo

Extract the archive into a writable folder. Open a terminal in the **UltraProt** folder that contains this README and run the command for your system.

**macOS (Apple silicon) or Linux (x86-64 or Arm64)**

```bash
bash run_demo.sh
```

**Windows x64 (PowerShell or Command Prompt)**

```powershell
.\run_demo.cmd
```

The launcher installs a private copy of Python 3.11.15 and its dependencies, downloads the four official model checkpoints (2.10 GB in total), verifies their SHA-256 digests and runs all seven tasks on the bundled 45 spectra. No existing Python environment, manual model download or administrator privileges are required.

**Desktop run time.** On a Mac mini (Apple M6, 16 GB, macOS 27.0.1), the 45-spectrum demo took 137.6 s on the first run and 33–36 s on subsequent runs. These times include Python startup, model loading and all seven tasks. They exclude environment setup, checkpoint downloads and output verification. The launcher records the demo process time in `timing.json`.

**Check the result.** Look for seven `PASS` lines and the path to a new folder under `outputs/`. Each run writes a task summary (`summary.json`), seven result tables, a comparison with the [A800 reference](examples/expected_output/) (`verification.json`) and a timing record (`timing.json`). The comparison requires matching peptide calls and rescored winners. Floating-point values are checked with [explicit tolerances](scripts/verify_demo.py). A failed check returns a nonzero exit code.

**Run again.** The launcher reuses `.ultraprot/` and `weights/`. Keep the folder in place once the environment is installed. To require a fully local run, append `--offline` after the first successful run on that backend. To resume an interrupted download, repeat the original command online.

### Devices and prerequisites

- Automatic selection uses NVIDIA CUDA on supported Windows and Linux x86-64 hosts, Apple MPS on supported Macs and CPU otherwise. The packaged Windows environment uses the CPU on AMD graphics systems. CatBoost rescoring runs on the CPU.
- Use `--device cpu`, `--device mps` or `--device cuda:0` to select a device. For example, `bash run_demo.sh --device cpu` or `.\run_demo.cmd --device cpu`. Try CPU if GPU memory is insufficient. CUDA and CPU installations on Windows and Linux use separate environments, so the first use of each requires network access. On macOS the two devices share one environment.
- The first run needs HTTPS access to PyPI, the uv Python distributions, Hugging Face and, on Windows or Linux, the PyTorch wheel index. Download time depends on the connection. Allow space for Python, dependencies and their caches in addition to the checkpoints. CUDA packages require more space.
- macOS and Linux need Bash, curl, unzip and either shasum or sha256sum. Use a glibc-based Linux distribution with CA certificates and the OpenMP runtime. Windows requires built-in Windows PowerShell and curl.exe. A short local Windows path helps avoid limits on long file names.

The manual installation instructions below are optional.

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
├── run_demo.sh                      # macOS and Linux launcher
├── run_demo.cmd                     # Windows x64 launcher
├── scripts/
│   ├── demo_launch.py               # Local environment, device selection and timing
│   ├── demo_weights.py              # Resumable downloads and integrity checks
│   ├── verify_demo.py               # Check the fresh outputs against the reference
│   ├── download_weights.py          # Download & SHA-256 verify weights from Hugging Face Hub
│   ├── export_weights.py            # Export slim inference .pt weights from Lightning .ckpt
│   ├── run_demo.py                  # End-to-end demo across all core tasks + UltraProt+
│   └── run_demo.sh                  # Wrapper for a manually installed environment
├── benchmarks/
│   ├── README.md                    # Scope, panel map & provenance for Main Figs. 2–5
│   ├── requirements.txt             # Isolated PyMOL / archival benchmark dependencies
│   ├── data/                        # Archived evaluation source data (Figs. 2a–5g, 86 MB)
│   └── scripts/                     # 23 panel scripts + benchmarks/scripts/reproduce.py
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

The one-command demo was tested on macOS 27.0.1 (Apple silicon, MPS and CPU), Windows 11 (x64, CPU) and Debian 12 (Arm64 container, CPU). The launcher installs Python 3.11.15, PyTorch 2.8.0, PyTorch Lightning 2.5.5, Transformers 4.57.1, NumPy 1.26.4 and CatBoost 1.2.10. The [dependency list](requirements.txt) and [macOS environment](examples/requirements-macos.txt) give the full requirements and version pins. Windows and Linux use platform-specific PyTorch packages.

**Original research environment and supported platforms**

- **Operating System:** The demo targets Linux (x86-64 and Arm64), macOS (Apple silicon) and Windows (x64). The original training environment used Linux x86-64.
- **Python:** `3.9+` (tested with `Python 3.9.19` on Linux and `Python 3.11.15` on macOS).
- **Core libraries (tested versions):** `torch 2.8.0+cu128`, `pytorch-lightning 2.5.5`, `transformers 4.57.1`, `numpy 1.23.5`, `scipy 1.10.1`, `pandas 2.3.3`, `scikit-learn 1.6.1`, `pyteomics`, `hydra-core 1.3.2`, `omegaconf 2.3.0`, `pyarrow 21.0.0`, `h5py 3.8.0`, `peft 0.17.1`, `safetensors 0.6.2`, `huggingface-hub 0.36.0`, `catboost 1.2.10` *(rescoring also verified on `catboost 1.2.8`)*, `polars >= 1.0.0` *(optional parquet bundle CLI)*.

### Hardware Requirements

- **Inference / Demo:** On Linux, we recommend at least 16 GB of system RAM and a CUDA GPU with at least 8 GB of VRAM. The demo used less than 3 GB of GPU memory on an NVIDIA A800-SXM4-80GB. On macOS, we tested the demo on a Mac mini with an Apple M6 GPU and 16 GB of unified memory. CPU execution is also supported.
- **Disk Space:** `~2.1 GB` for all four float32 inference checkpoints.
- **Large-Scale Pretraining:** Multi-GPU Linux node (e.g., `8 × 80 GB` H100/A800/A100 GPUs) with `bfloat16` mixed precision.

---

## Manual installation (optional)

Allow **3–5 minutes** for installation, excluding the separate checkpoint download. On the Mac mini, creating a Python 3.11.15 environment and installing the dependencies with uv 0.11.11 took **3 min 34 s** with an empty package cache. Installation time depends on network speed and caching. For the [tested macOS environment](examples/requirements-macos.txt), use Python 3.11 and install the listed packages with `pip install -r examples/requirements-macos.txt` in a fresh environment.

```bash
git clone https://github.com/AIMS-Lab-HKUSTGZ/UltraProt.git
cd UltraProt

conda create -n ultraprot python=3.10 -y
conda activate ultraprot

# On NVIDIA systems, select a compatible PyTorch build (https://pytorch.org/get-started/locally/).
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

## Running the demo in a manually prepared environment

Run all six core tasks plus UltraProt+ rescoring on the bundled **45-spectrum human IgG1 heavy-chain trypsin subset** (`MSV000079801`, `examples/demo_igg1_trypsin.mgf`, `105 KB`; library of `40` targets + `120` isobaric decoys):

```bash
bash scripts/run_demo.sh weights outputs/demo_run
```

The demo selects CUDA first, then Apple MPS, then CPU. To select a device explicitly, run `python scripts/run_demo.py --device mps` or use `--device cpu` or `--device cuda:0`. The default paths are `weights/` and `outputs/demo_run/`.

**Desktop runtime with a prepared environment.** On a Mac mini (Apple M6, 16 GB unified memory, macOS 27.0.1, PyTorch 2.8.0), the 45-spectrum demo took **33.3 s** from launch to completion (median of three runs in separate processes after warm-up, range 33.1–34.0 s). This includes Python startup, loading all four local checkpoints, neural inference on the Apple GPU and CatBoost rescoring on the CPU. The median time reported by the script after imports was **26.3 s**. The first launch may take longer. The top-ranked peptides after rescoring matched the A800 reference for all 45 spectra. Individual scores can differ across devices.

If `catboost` is installed in a separate environment, execute the rescoring step directly on the exported evidence table:

```bash
python -m src.inference.ultraprot_plus rescore \
  --evidence outputs/demo_run/ultraprot_plus_evidence.tsv \
  --output outputs/demo_run/ultraprot_plus_rescored.tsv \
  --summary-json outputs/demo_run/ultraprot_plus_rescore_summary.json
```

### Expected Demo Output (`NVIDIA A800-SXM4-80GB`)

Reference outputs are stored in [`examples/expected_output/`](examples/expected_output/). The script reported **16.2 s** on this system, including loading all four local checkpoints and excluding Python startup and imports.

| Task | Model | Verified Result on 45-Spectrum IgG1 Demo | Stage Time |
| :--- | :--- | :--- | ---: |
| **1. Contrastive database search** | Config I | Top-1 exact I/L = **44 / 45 (97.8%)** | 0.30 s |
| **2. Mass-constrained *de novo* (`beam=5`)** | Config I | Top-1 exact I/L = **42 / 45 (93.3%)** | 2.92 s |
| **3. Spectral clustering (`k=20`, average linkage)** | Config I | Purity = **0.933**, ARI = **0.871** *(intra cos **0.942** vs inter **0.036**)* | 0.01 s |
| **4. Fragment-ion intensity prediction** | Config II | Median cosine = **0.8971** *(mean **0.8507**)*, median SA = **0.7088** *(`n=44`)* | 1.44 s |
| **5. Retention time (`iRT`) prediction** | Config III | Pearson *r* = **0.9534**, Spearman *ρ* = **0.9512** *(median residual **73.8 s**)* | 1.31 s |
| **6. Collision cross-section (`CCS`) prediction** | Config IV | Range **322.0–731.2 Å²** *(`2+` **372.4**, `3+` **514.0**, `4+` **658.5** Å²)* | 2.65 s |
| **7. UltraProt+ rescoring (`Algorithm S1`)** | Config I–III + CatBoost | `43/45` consensus spectra (`43` pos / `221` neg); top-1 **44/45 → 45/45 (100.0%)** | 0.39 s *(incl. TF)* |

The manual command saves these files in `outputs/demo_run/`: `summary.json`, `database_search_top1.tsv`, `denovo_predictions.tsv`, `clustering_assignments.tsv`, `property_predictions.tsv`, `ultraprot_plus_evidence.tsv`, `ultraprot_plus_identities.tsv`, and `ultraprot_plus_rescored.tsv`.

---

## Reproducing Main Figures 2–5

Archived evaluation source data and deterministic reproduction scripts for **Main Figures 2–5** are bundled under [`benchmarks/`](benchmarks/README.md). From the repository root, run:

```bash
python3 benchmarks/scripts/reproduce.py
```

This generates and validates all **59 summary/plotting CSV tables** (`Figs. 2a–5g`) and **9 HLA-I structural PNG renders** (`Fig. 4e`) into a timestamped folder under `outputs/benchmarks/` in ~6 seconds (after first-time runtime setup).

- **Zero dependency conflict with UltraProt:** The 22 tabular/statistical scripts reuse your active Python environment (or `.venv` / `.ultraprot/env-*`) whenever `numpy >= 1.23.5` is present, leaving UltraProt's `numpy<2.0` environment untouched. Only `Fig4e.py` uses an isolated PyMOL runtime (`outputs/benchmarks/.runtime-3.11`).
- **Offline / tabular-only mode:** Pass `--skip-pymol` to regenerate all 59 CSV tables without installing PyMOL (the three `Fig. 4e` PDB SHA-256 checksums and atom counts are still verified). Pass `--isolated` to run all 23 scripts inside the pinned archival runtime, or `--only Fig2ab Fig5e` to run selected panels. See [`benchmarks/README.md`](benchmarks/README.md) for the full panel-to-script table and data provenance notes.

---

## Running on Custom Data

All Hydra entry points resolve paths relative to `PROJECT_ROOT` (defaulting to `.`). Invoke commands from the repository root.

### 1. Database Indexing & Contrastive Search
Database building defaults to `datasets.use_faiss=false` so indexing and mass-filtered search run directly on `embeddings.npy` and `masses.npy` without requiring FAISS (pass `datasets.use_faiss=true` if `faiss-cpu` is installed).

```bash
python -m src.main.inference.search.build_database \
  general=build_database datasets=retrieval_build_database \
  datasets.target_database="['path/to/library.fasta']" \
  datasets.database_dir="outputs/my_db"

python -m src.main.inference.search.search \
  general=retrieval datasets=retrieval_search \
  datasets.data_dir="['path/to/spectra.mgf']" \
  datasets.database_dir="outputs/my_db"
```

### 2. Mass-Constrained *De Novo* Sequencing

Run this command from the repository root with the project environment active and `weights/ultraprot_pretrain.pt` in place.

```bash
python -m src.main.inference.denovo.denovo general=denovo datasets=denovo "datasets.test_paths=[your_spectra.mgf]"
```

Replace `your_spectra.mgf` with your MGF file (verified input format; mzML reading via `pyteomics` additionally requires the optional `psims` package). Supply the precursor m/z, charge and fragment peaks for each spectrum. For MGF files, `TITLE` identifies the spectrum and the optional `SEQ` field supplies the reference peptide. Without `SEQ`, the reference field stays empty. Each JSONL record in `prediction_results/` contains the spectrum identifier, predicted peptide sequences and confidence scores. Use `general.result_dir=another_directory` to keep outputs from separate runs.

If you used the one-command demo, replace `python` in the command with `.ultraprot/env-mac/bin/python` on macOS, `.ultraprot/env-cpu/bin/python` on Linux CPU or `.ultraprot/env-cpu/Scripts/python.exe` on Windows CPU. For CUDA environments, use the installed `env-cu126` or `env-cu128` directory in place of `env-cpu`.

### 3. Fragment-Ion Intensity, RT, and CCS Prediction
```bash
# Fragment-ion intensity simulation (Configuration II)
# Input CSV/TSV requires columns: `peptide`, `charge`, `precursor_mz` (optional: `activation`, `nce`, `scan_id`).
python -m src.main.inference.simulation.simulation \
  general=simulation datasets=simulation \
  general.load_weights=weights/ultraprot_intensity.pt \
  datasets.test_paths="['path/to/peptides.csv']"

# Retention time prediction (Configuration III)
# Input CSV requires `sequence` (optional: `retention_time` in minutes, or `irt_scaled`).
# Predictions are written in iRT space (`irt_pred`); call `calibrate_irt_to_rt_from_csv()` to
# calibrate to chromatographic minutes before computing minute-scale MAE.
python -m src.main.inference.meta.metapredict \
  general=property datasets=property \
  datasets.task=rt general.load_weights=weights/ultraprot_rt.pt \
  datasets.test_path="path/to/rt_peptides.csv"

# Collision cross-section prediction (Configuration IV)
# Input CSV requires `sequence` and `charge` (optional: `ccs` in Å², or `ccs_scaled`).
python -m src.main.inference.meta.metapredict \
  general=property datasets=property \
  datasets.task=ccs general.load_weights=weights/ultraprot_ccs.pt \
  datasets.test_path="path/to/ccs_peptides.csv"
```

### 4. UltraProt+ Unified Inference & Rescoring
See [`src/inference/ultraprot_plus/README.md`](src/inference/ultraprot_plus/README.md) for the `ultraprot-plus-input-v1` schema, teacher-forcing CLI, and Python API (`rescore_runs`, `softmax_null_competition`, `select_top_psm_per_spectrum`, `compute_tdc_qvalues`, `compute_peptide_qvalues`).

### 5. Training & Fine-Tuning
- **Configuration I (Pretraining):** `src/main/train/pretrain.py` (`datasets=pretrain train=pretrain`)
- **Configuration II (Fragment intensity):** `src/main/train/simulation_finetune.py` (`general=finetune datasets=simulation train=simulation_finetune`)
- **Configurations III & IV (RT / CCS):** `src/main/train/property_finetune.py` (`general=finetune datasets=property train=property_finetune general.resume=weights/ultraprot_pretrain.pt datasets.task=rt datasets.steps=270000` for RT; `datasets.task=ccs datasets.steps=140700` for CCS; training CSVs require standardized `irt_scaled` or `ccs_scaled`)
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
