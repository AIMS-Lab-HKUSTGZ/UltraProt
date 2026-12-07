# Lightweight Demo Dataset (`MSV000079801` Human IgG1 Trypsin Subset)

This folder contains a compact, fully public demonstration dataset extracted from the **Human IgG1 monoclonal antibody** heavy-chain trypsin digest (`MSV000079801`, `Heavy-Chain-Trypsin-1.mgf`), suitable for running all six **π-UltraProt** tasks plus **UltraProt+** rescoring in seconds:

- `demo_igg1_trypsin.mgf` — 45 tandem mass spectra spanning multiple charge states (`2+`–`4+`), 20 distinct peptides (2–3 replicate spectra per peptide for clustering evaluation), retention times (`RTINSECONDS`), and ground-truth sequence annotations (`SEQ`).
- `demo_peptides.tsv` — Deduplicated `(peptide, charge)` table with mean observed `RTINSECONDS` and acquisition metadata.
- `demo_database.fasta` — Compact target–decoy peptide library containing the true target peptides, additional background IgG1 peptides, and isobaric reversed/shuffled pseudo-tryptic decoys (`>DECOY_*`, preserving exact precursor neutral mass to stress-test embedding search, teacher forcing, and `UltraProt+` rescoring).
- `expected_output/` — Reference outputs generated on an NVIDIA A800-SXM4-80GB GPU with the four official `ultraprot-weights-v1` checkpoints.
