from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Iterator, List, Tuple
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info
from tqdm import tqdm

from src.utils.constants import AA_TO_IDX, RESIDUE_MASSES
from src.utils.peptide_utils import normalize_modification
from .base_dataset import BaseMassSpecDataset


@dataclass
class PeptideRecord:
    """Stores metadata for a single peptide (tokenization is deferred; only the string is retained)."""
    peptide: str
    is_decoy: bool
    mass: float  # Precomputed neutral mass used for sorting


class PeptideDataset(BaseMassSpecDataset, IterableDataset):
    """Iterable dataset that loads peptide strings from FASTA files and returns tokenized tensors."""

    SUPPORTED_EXTS = {".fasta", ".fa", ".fas", ".faa"}

    def __init__(
        self,
        target_data_paths: List[str],
        *,
        rank: int = 0,
        world_size: int = 1,
        deduplicate: bool = True,
        show_progress: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.rank = rank
        self.world_size = max(1, world_size)
        self.deduplicate = deduplicate
        self.show_progress = show_progress and rank == 0

        # PTM config from kwargs or defaults
        ptm_cfg = kwargs.get("ptm", {})
        self.ptm_enabled = ptm_cfg.get("enabled", True) if isinstance(ptm_cfg, dict) else True
        self.ptm_acetyl = ptm_cfg.get("acetyl", True) if isinstance(ptm_cfg, dict) else True
        self.ptm_oxidation = ptm_cfg.get("oxidation", True) if isinstance(ptm_cfg, dict) else True
        self.ptm_max = ptm_cfg.get("max_per_peptide", 1) if isinstance(ptm_cfg, dict) else 1

        # Use base residue mass table
        self.modified_residue_masses = RESIDUE_MASSES.copy()

        self.target_data_paths = self._expand_paths(target_data_paths)
        self.records = self._load_peptides_strings_only()
        self.total_samples = len(self.records)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _expand_paths(self, data_paths: List[str]) -> List[Path]:
        """Expand file and directory paths into a list of supported FASTA files."""
        if not data_paths:
            return []
        expanded: List[Path] = []
        for raw_path in data_paths:
            path = Path(raw_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Peptide data path not found: {path}")
            if path.is_dir():
                for file in sorted(path.iterdir()):
                    if file.suffix.lower() in self.SUPPORTED_EXTS:
                        expanded.append(file)
            else:
                if path.suffix.lower() not in self.SUPPORTED_EXTS:
                    raise ValueError(f"Unsupported peptide file type: {path}. Supported: {self.SUPPORTED_EXTS}")
                expanded.append(path)
        if not expanded:
            raise ValueError("No valid FASTA files were found.")
        return expanded

    def _parse_fasta(self, path: Path) -> List[Tuple[str, bool]]:
        """Parse a FASTA file and return ``(sequence, is_decoy_header)`` tuples."""
        entries: List[Tuple[str, bool]] = []
        current_seq: List[str] = []
        current_decoy = False
        with path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_seq:
                        seq = "".join(current_seq)
                        if seq:
                            entries.append((seq, current_decoy))
                        current_seq = []
                    header = line[1:].strip().lower()
                    current_decoy = header.startswith(("decoy_", "decoy|", "rev_", "rev|"))
                else:
                    current_seq.append(line)

        if current_seq:
            seq = "".join(current_seq)
            if seq:
                entries.append((seq, current_decoy))
        return entries

    def _split_display_tokens(self, peptide: str) -> List[str]:
        """Split a peptide string into validated N-term/residue tokens without losing existing mods."""
        seq = normalize_modification(peptide.strip())
        tokens: List[str] = []
        pos = 0
        pattern = re.compile(r"\([^)]+\)|[A-Z](?:\([^)]+\))?")
        for m in pattern.finditer(seq):
            if m.start() != pos:
                raise ValueError(f"Unsupported residue or modification token in peptide: {peptide}")
            tokens.append(m.group(0))
            pos = m.end()
        if pos != len(seq) or not tokens:
            raise ValueError(f"Unsupported residue or modification token in peptide: {peptide}")
        # Validate every token against model vocabulary (after I->L and bare C->CAM)
        for tok in tokens:
            mapped = tok.replace("I", "L")
            if mapped == "C":
                mapped = "C(carbamidomethyl)"
            if mapped not in AA_TO_IDX or mapped in ("[PAD]", "[EOS]", "[CLS]", "[DEC]"):
                raise ValueError(f"Unsupported token '{tok}' in peptide: {peptide}")
        if len(tokens) + 1 > self.max_len:
            raise ValueError(
                f"Peptide length {len(tokens)} exceeds max_len-1 ({self.max_len - 1}): {peptide}"
            )
        return tokens

    def _canonical_key(self, peptide: str) -> str:
        """Model-equivalent canonical key (I/L-merged, bare C->CAM) for collision checks."""
        return "".join(self._parse_peptide_tokens(peptide))

    def _reverse_peptide(self, peptide: str) -> str:
        """
        Token-level sequence reversal that preserves modification attachment.

        Example: (acetyl)PEPM(ox)TIDER -> (acetyl)REDITM(ox)PEP
        (unlike naive string reversal, which would move N-terminal acetyl to the C-terminus).
        """
        tokens = self._split_display_tokens(peptide)
        # Separate N-terminal modifications from residue tokens
        n_term = []
        body = []
        for t in tokens:
            if t.startswith("(") and t.endswith(")"):
                n_term.append(t)
            else:
                body.append(t)
        # Reverse only the sequence body while keeping N-terminal modifications at the front
        return "".join(n_term + body[::-1])
    
    def _generate_modification_variants(self, peptide: str) -> List[str]:
        """
        Generate post-translational modification variants controlled by self.ptm_*.

        Parses existing modification tokens first so already-modified residues
        (e.g. ``M(ox)`` or ``(acetyl)...``) are never double-modified.
        """
        tokens = self._split_display_tokens(peptide)
        normalized_seq = "".join(tokens)
        if not self.ptm_enabled:
            return [normalized_seq]

        MAX_VARIANTS = 8
        variants = [normalized_seq]
        has_nterm = bool(tokens and tokens[0].startswith("("))

        if self.ptm_acetyl and not has_nterm:
            # Acetyl only on protein N-terminal peptides (not starting K/R after trypsin)
            if tokens and tokens[0][0] not in ('K', 'R') and len(tokens) + 2 <= self.max_len:
                variants.append("(acetyl)" + normalized_seq)

        if self.ptm_oxidation:
            for i, tok in enumerate(tokens):
                # Only oxidize unmodified methionine tokens; skip existing M(ox)
                if tok == "M":
                    ox_tokens = tokens[:i] + ["M(ox)"] + tokens[i + 1:]
                    variants.append("".join(ox_tokens))

        seen = set()
        unique = []
        for v in variants:
            if v not in seen:
                seen.add(v)
                unique.append(v)
                if len(unique) >= MAX_VARIANTS:
                    break
        return unique
    
    def _parse_peptide_tokens(self, peptide: str) -> List[str]:
        """
        Parse a modified peptide sequence into model-canonical amino acid and modification tokens.
        """
        tokens = self._split_display_tokens(peptide)
        out: List[str] = []
        for tok in tokens:
            mapped = tok.replace("I", "L")
            if mapped == "C":
                mapped = "C(carbamidomethyl)"
            out.append(mapped)
        return out
    
    def _tokenize_peptide(self, peptide: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize a single peptide on demand using the base class method."""
        # Delegate to parent class _process_peptide
        return self._process_peptide(peptide)

    def _compute_peptide_mass(self, variant: str) -> float:
        """Compute neutral residue mass (excluding terminal H2O) across validated tokens."""
        aa_tokens = self._parse_peptide_tokens(variant)
        mass = 0.0
        for tok in aa_tokens:
            if tok not in self.modified_residue_masses:
                raise ValueError(f"Unknown residue/modification mass for token '{tok}' in peptide: {variant}")
            mass += float(self.modified_residue_masses[tok])
        return mass

    def _load_peptides_strings_only(self) -> List[PeptideRecord]:
        """Load peptide strings without immediate tokenization to speed up initialization."""
        raw_entries: List[Tuple[str, bool]] = []
        
        target_paths = self.target_data_paths
        if self.show_progress:
            target_paths = tqdm(target_paths, desc="Reading FASTA files", unit="file")
        
        for path in target_paths:
            raw_entries.extend(self._parse_fasta(path))
        
        if not raw_entries:
            raise ValueError("No peptides found in FASTA files.")

        has_explicit_decoys = any(is_decoy for _, is_decoy in raw_entries)
        all_records: List[PeptideRecord] = []

        if has_explicit_decoys:
            if self.show_progress:
                print(
                    "Detected explicit DECOY headers in FASTA; preserving target/decoy labels "
                    "without generating additional reversed decoys."
                )
            seen_targets: set[str] = set()
            seen_decoys: set[str] = set()
            # Pass 1: collect all explicit targets first (order-independent)
            for peptide, is_decoy in raw_entries:
                if is_decoy:
                    continue
                for variant in self._generate_modification_variants(peptide):
                    ckey = self._canonical_key(variant)
                    if ckey not in seen_targets:
                        seen_targets.add(ckey)
                        mass = self._compute_peptide_mass(variant)
                        all_records.append(PeptideRecord(peptide=variant, is_decoy=False, mass=mass))
            # Pass 2: collect explicit decoys that do not collide with any target (I/L-equivalent)
            for peptide, is_decoy in raw_entries:
                if not is_decoy:
                    continue
                for variant in self._generate_modification_variants(peptide):
                    ckey = self._canonical_key(variant)
                    if ckey not in seen_targets and ckey not in seen_decoys:
                        seen_decoys.add(ckey)
                        mass = self._compute_peptide_mass(variant)
                        all_records.append(PeptideRecord(peptide=variant, is_decoy=True, mass=mass))
        else:
            if self.show_progress:
                print("Generating target and decoy modification variants and computing masses...")
            iterator = raw_entries
            if self.show_progress:
                iterator = tqdm(raw_entries, desc="Processing peptides", unit="peptide")

            # Pass 1: collect ALL target variants first so target/decoy labels never depend on FASTA line order
            target_variants: List[Tuple[str, float]] = []
            target_canonical_keys: set[str] = set()
            for peptide, _ in iterator:
                for variant in self._generate_modification_variants(peptide):
                    ckey = self._canonical_key(variant)
                    if ckey not in target_canonical_keys:
                        target_canonical_keys.add(ckey)
                        mass = self._compute_peptide_mass(variant)
                        target_variants.append((variant, mass))
                        all_records.append(PeptideRecord(peptide=variant, is_decoy=False, mass=mass))

            # Pass 2: generate reversed decoys skipping any I/L-equivalent collision with any target
            decoy_canonical_keys: set[str] = set()
            for variant, mass in target_variants:
                reversed_variant = self._reverse_peptide(variant)
                rev_key = self._canonical_key(reversed_variant)
                if rev_key not in target_canonical_keys and rev_key not in decoy_canonical_keys:
                    decoy_canonical_keys.add(rev_key)
                    all_records.append(PeptideRecord(peptide=reversed_variant, is_decoy=True, mass=mass))

        if not all_records:
            raise ValueError("PeptideDataset was initialized with zero valid peptides.")
        
        # Step 3: deterministic global sort by mass (tie-broken by peptide, decoy flag)
        if self.show_progress:
            print("Sorting peptides by mass...")
        all_records.sort(key=lambda r: (r.mass, r.peptide, r.is_decoy))
        
        if self.show_progress:
            target_count = sum(1 for r in all_records if not r.is_decoy)
            decoy_count = sum(1 for r in all_records if r.is_decoy)
            print(f"Loaded {target_count} target peptides and {decoy_count} decoy peptides (sorted by mass).")
        
        return all_records

    # ------------------------------------------------------------------
    # IterableDataset API
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return math.ceil(self.total_samples / max(1, self.world_size))

    def __iter__(self) -> Iterator[dict]:
        worker = get_worker_info()
        if worker is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker.id
            num_workers = worker.num_workers

        total_workers = self.world_size * num_workers
        global_worker_id = self.rank * num_workers + worker_id

        for idx in range(global_worker_id, self.total_samples, total_workers):
            yield self._get_item(self.records[idx])

    def _get_item(self, record: PeptideRecord) -> dict:
        """Build a sample dictionary from a PeptideRecord with lazy tokenization."""
        # Lazy tokenization: tokenize only when yielded
        tokens, mask = self._tokenize_peptide(record.peptide)
        return {
            "peptide_token": tokens,
            "peptide_mask": mask,
            "peptide": record.peptide,
            "decoy": record.is_decoy,
            "pep_mass": record.mass,  # Precomputed peptide mass
        }
