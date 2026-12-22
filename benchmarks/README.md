# Main Figures 2–5 Source Data & Reproduction Suite

This directory contains the archived evaluation source data (`benchmarks/data/`) and deterministic reproduction scripts (`benchmarks/scripts/`) for **Main Figures 2–5** of:

> *π-UltraProt: a multimodal foundation model with run-adaptive rescoring for proteomics mass spectrometry*

## Scope

- **Included here:** Archived per-spectrum, per-peptide, per-protein, and per-cohort evaluation tables plus 23 panel scripts and a single runner (`benchmarks/scripts/reproduce.py`) that deterministically regenerate all **59 summary/plotting CSV tables** for **Figs. 2a–i, 3a–f, 4a–g, and 5a–g** and all **9 rendered HLA-I structural PNG views** for **Fig. 4e**.
- **Hosted separately in this repository:** Model architecture, training/inference code, and the one-command 45-spectrum demo live under `src/`, `scripts/`, and `examples/` (see the root [`README.md`](../README.md)). Main Figure 1 and Supplementary Figures S1–S23 are outside this bundle.

## Quick Start

Run from the **UltraProt repository root**:

```bash
# Full reproduction: 59 CSV tables + 9 Fig. 4e PyMOL PNG renders
python3 benchmarks/scripts/reproduce.py
```

### Environment & NumPy Compatibility

UltraProt's main deep-learning environment uses `numpy<2.0` (`numpy>=1.23.5,<2.0`), whereas `pymol-open-source==3.2.0a0.post5918` requires `numpy==2.4.6`. To preserve full compatibility without touching UltraProt's dependencies:

- **22 tabular/statistical scripts** automatically reuse the active Python environment (or `.venv` / `.ultraprot/env-*`) whenever `numpy >= 1.23.5` is available.
- **Fig. 4e (`Fig4e.py`)** automatically provisions and uses a separate isolated runtime (`outputs/benchmarks/.runtime-3.11`) with pinned `numpy==2.4.6` and `pymol-open-source==3.2.0a0.post5918`.

### Common Options

```bash
# Offline / lightweight mode: reproduce all 59 CSV tables without installing PyMOL
# (still verifies all three Fig. 4e PDB SHA-256 digests and atom counts)
python3 benchmarks/scripts/reproduce.py --skip-pymol

# Bit-exact archival mode: run all 23 scripts inside the pinned isolated runtime
python3 benchmarks/scripts/reproduce.py --isolated

# Run specific panels only
python3 benchmarks/scripts/reproduce.py --only Fig2ab Fig5e Fig5f Fig5g --skip-pymol

# Custom output directory and worker count
python3 benchmarks/scripts/reproduce.py --output /path/to/results --jobs 4
```

Outputs are validated (non-empty CSV headers/columns and valid PNG headers) before being published atomically to a timestamped folder under `outputs/benchmarks/run_YYYYMMDD_HHMMSS_*/Fig2`–`Fig5`.

## Panel-to-Script Map

| Script | Manuscript Panels | Input Data (`benchmarks/data/<stem>/`) | Generated Outputs |
| :--- | :--- | :--- | :--- |
| `scripts/reproduce.py` | Orchestrator & validator for all 23 panels | All `data/Fig*/` directories | 59 CSVs + 9 PNGs under `outputs/benchmarks/` |
| `scripts/Fig2ab.py` | Fig. 2a, 2b (nine-species top-5 de novo recall) | `spectra.csv.gz`, `xuanji_cutoffs.csv`, `provenance/` | `2a.csv`, `2b.csv` |
| `scripts/Fig2cd.py` | Fig. 2c, 2d (top-20 ranking, MRR, confidence–length) | `2c_topk_source.csv`, `2d_cells.csv` | `2c.csv`, `2d_rank.csv`, `2d_heatmap.csv` |
| `scripts/Fig2e.py` | Fig. 2e (six-protease IgG1 sequencing) | `2e_radar_counts.csv`, `2e_heavy_chain_histograms.json` | `2e_radar.csv`, `2e_retention.csv` |
| `scripts/Fig2f.py` | Fig. 2f (97-RAW peptide intersections, 7 workflows) | `2f_intersections.csv` | `2f_totals.csv`, `2f_intersections.csv` |
| `scripts/Fig2g.py` | Fig. 2g (PSM identification rate across FDR) | `2g_curves.csv` | `2g.csv`, `2g_at_1pct.csv` |
| `scripts/Fig2h.py` | Fig. 2h (pre-FDR target/decoy score distributions) | `2h_histograms.csv` | `2h.csv` |
| `scripts/Fig2i.py` | Fig. 2i (paired 97-RAW gains & single-RAW runtime) | `2i_pairs.csv`, `2i_timing.csv` | `2i_pairs.csv`, `2i_summary.csv`, `2i_timing.csv` |
| `scripts/Fig3a.py` | Fig. 3a (RT & CCS benchmarks and hex density) | `predictions.csv.gz` | `3a.csv`, `3a_density.csv` |
| `scripts/Fig3b.py` | Fig. 3b (fragment intensity across 7 MS/MS sets) | `similarities.csv.gz` | `3b.csv` |
| `scripts/Fig3cd.py` | Fig. 3c, 3d (CSF replicate fragment examples) | `fragment_intensities.csv`, `background_peaks.csv` | `3cd_ions.csv`, `3cd_scores.csv` |
| `scripts/Fig3ef.py` | Fig. 3e, 3f (HeLa spectral clustering curves & caps) | `clustering.csv` | `3e.csv`, `3f.csv` |
| `scripts/Fig4ab.py` | Fig. 4a, 4b (HAP1 HLA-I cohort & intersections) | `experiments.csv`, `intersections.csv` | `4a.csv`, `4b.csv`, `4b_intersections.csv` |
| `scripts/Fig4c.py` | Fig. 4c (HLA-I top-1 de novo agreement vs search) | `agreement.csv.gz` | `4c.csv` |
| `scripts/Fig4d.py` | Fig. 4d (MHCflurry percentiles & multi-evidence) | `hla_predictions.csv.gz`, `evidence.csv.gz` | `4d_distribution.csv`, `4d_density.csv`, `4d_patterns.csv`, `4d_support.csv` |
| `scripts/Fig4e.py` | Fig. 4e (PMGen AlphaFold HLA-I groove models) | `models.csv`, `views.json`, 3 `.pdb` structures | 9 rendered `.png` views (`pymol2`) |
| `scripts/Fig4f.py` | Fig. 4f (ERAP1 vs SPPL3 within-protein remodeling) | `pair_metadata.csv`, `pair_ratios.csv`, `paired_abundance.csv` | `4f_pairs.csv`, `4f_cdf.csv`, `4f_summary.csv`, `4f_proteins.csv`, `4f_inset.csv`, `4f_boxes.csv` |
| `scripts/Fig4g.py` | Fig. 4g (NDC80 epitope rebalancing in HAP1 & A375) | `hap1_ratios.csv`, `hap1_abundance.csv`, `a375_ratios.csv` | `4g_hap1.csv`, `4g_replicates.csv`, `4g_signals.csv`, `4g_a375.csv`, `4g_fold.csv` |
| `scripts/Fig5ab.py` | Fig. 5a, 5b (gastric 50-RAW totals & regional medians) | `intersections.csv`, `regional_counts.csv` | `5a.csv`, `5a_intersections.csv`, `5b.csv` |
| `scripts/Fig5c.py` | Fig. 5c (gastric top-1 de novo agreement) | `agreement.csv.gz` | `5c_patient.csv`, `5c_cohort.csv` |
| `scripts/Fig5d.py` | Fig. 5d (gastric peptide support metrics) | `support.csv` | `5d.csv` |
| `scripts/Fig5e.py` | Fig. 5e (signal-stratified quantifiable recovery) | `signal.csv.gz` | `5e.csv`, `5e_quartiles.csv`, `5e_per_raw.csv` |
| `scripts/Fig5f.py` | Fig. 5f (abundance-decile proteins & seq. coverage) | `abundance.csv.gz`, `sequence_coverage.csv.gz` | `5f_deciles.csv`, `5f_coverage.csv` |
| `scripts/Fig5g.py` | Fig. 5g (49-patient gastric prevalence & validation) | `protein_prevalence.csv.gz`, `paired_abundance.csv`, `olink_paired.csv`, `external_validation.csv` | `5g_prevalence.csv`, `5g_global.csv`, `5g_ratios.csv`, `5g_boxes.csv`, `5g_deltas.csv`, `5g_olink.csv`, `5g_reported.csv` |

## Data Provenance Notes

- **Integrity checks:** `Fig2ab.py` verifies the SHA-256 digest of `data/Fig2ab/spectra.csv.gz` against `data/Fig2ab/provenance/spectra.sha256`. `Fig4e.py` (and `reproduce.py --skip-pymol`) verifies the SHA-256 digests and atom counts of all three `.pdb` models against `data/Fig4e/models.csv`.
- **Fig. 2e (`2e_radar_counts.csv`):** As documented in Methods Section 4.12, the 73 fewer IgG1 heavy-chain spectra evaluated for UltraProt across the five shared proteases reflect the pre-specified exclusion of N-terminal ammonia-loss annotations.
- **Fig. 3ef (`clustering.csv`):** The threshold sweep follows the exact grid documented in Supplementary Note 4 (72 points for UltraProt, 56 for GLEAMS, 32 for MaRaCluster, 13 for Spectra-cluster, and 9 for Falcon).
- **Fig. 4d (`hla_predictions.csv.gz`):** As documented in Supplementary Fig. S10, set membership uses I/L equivalence while MHCflurry predictions retain observed I/L-resolved sequences (accounting for 900 Sage-exclusive predictions versus 897 I/L-merged peptides in Fig. 4b).
- **Fig. 4g (`a375_ratios.csv`):** Biological unit 3 of ERAP1 Allotype 2 has an intentionally blank `log2_ratio` because `ALNEQIARL` was not observed in that replicate; ratios are summarized on observed positive values without imputation.
