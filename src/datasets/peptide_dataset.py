from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterator, List, Tuple
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info
from tqdm import tqdm

from src.utils.constants import RESIDUE_MASSES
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

    def _parse_fasta(self, path: Path) -> List[str]:
        """Parse a FASTA file and return the list of sequences."""
        sequences: List[str] = []
        current_seq = []
        with path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_seq:
                        seq = "".join(current_seq)
                        if seq:
                            sequences.append(seq)
                        current_seq = []
                else:
                    current_seq.append(line)

        if current_seq:
            seq = "".join(current_seq)
            if seq:
                sequences.append(seq)
        return sequences

    def _reverse_peptide(self, peptide: str) -> str:
        """
        Token-level sequence reversal that preserves modification attachment.

        Example: (acetyl)PEPM(ox)TIDER -> (acetyl)REDITM(ox)PEP
        (unlike naive string reversal, which would move N-terminal acetyl to the C-terminus).
        """
        tokens = self._parse_peptide_tokens(peptide)
        # Separate N-terminal modifications from residue tokens
        n_term = []
        body = []
        for t in tokens:
            if t.startswith("(") and t.endswith(")") and t not in ("[EOS]", "[PAD]", "[CLS]"):
                n_term.append(t)
            else:
                body.append(t)
        # Reverse only the sequence body while keeping N-terminal modifications at the front
        return "".join(n_term + body[::-1])
    
    def _generate_modification_variants(self, peptide: str) -> List[str]:
        """
        Generate post-translational modification variants controlled by self.ptm_*.

        - ptm_enabled=False: return only the unmodified peptide.
        - ptm_acetyl=True: add N-terminal acetylation.
        - ptm_oxidation=True: add M -> M(ox) variants (one per methionine).
        - ptm_max=1: at most one PTM per peptide (no combinations).
        """
        if not self.ptm_enabled:
            return [peptide]

        MAX_VARIANTS = 8
        variants = [peptide]

        if self.ptm_acetyl:
            # Acetyl only on protein N-terminal peptides (not starting K/R after trypsin)
            if peptide and peptide[0] not in ('K', 'R'):
                variants.append(f"(acetyl){peptide}")

        if self.ptm_oxidation:
            for i, aa in enumerate(peptide):
                if aa == "M":
                    ox = peptide[:i] + "M(ox)" + peptide[i + 1:]
                    variants.append(ox)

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
        Parse a modified peptide sequence into amino acid and modification tokens.
        Mirrors the regex splitting logic of BaseMassSpecDataset.
        """
        import re
        # Mirror BaseMassSpecDataset preprocessing
        peptide = peptide.replace("I", "L")
        tokens = re.split(r"(?<=.)(?=[A-Z])", peptide)
        # Map unmodified C to C(carbamidomethyl)
        tokens = ['C(carbamidomethyl)' if x == 'C' else x for x in tokens]
        return tokens
    
    def _tokenize_peptide(self, peptide: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize a single peptide on demand using the base class method."""
        # Delegate to parent class _process_peptide
        return self._process_peptide(peptide)

    def _load_peptides_strings_only(self) -> List[PeptideRecord]:
        """Load peptide strings without immediate tokenization to speed up initialization."""
        # Step 1: read all target peptides from FASTA files
        target_peptides: List[str] = []
        
        target_paths = self.target_data_paths
        if self.show_progress:
            target_paths = tqdm(target_paths, desc="Reading FASTA files", unit="file")
        
        for path in target_paths:
            sequences = self._parse_fasta(path)
            target_peptides.extend(sequences)
        
        if not target_peptides:
            raise ValueError("No peptides found in FASTA files.")
        
        # Step 2: generate target modification variants, compute masses, and construct reversed decoys
        all_records: List[PeptideRecord] = []
        target_set_all = set()  # Set of all target and decoy variants for deduplication
        
        if self.show_progress:
            print("Generating target and decoy modification variants and computing masses...")
        
        iterator = target_peptides
        if self.show_progress:
            iterator = tqdm(target_peptides, desc="Processing peptides", unit="peptide")
        
        for peptide in iterator:
            # Generate target modification variants
            variants = self._generate_modification_variants(peptide)
            for variant in variants:
                if variant not in target_set_all:  # Deduplicate
                    target_set_all.add(variant)
                    # Compute neutral residue mass (excluding terminal H2O) across modification-aware tokens
                    aa_tokens = self._parse_peptide_tokens(variant)
                    mass = sum(m for tok in aa_tokens if (m := self.modified_residue_masses.get(tok, 0.0)) > 0)
                    all_records.append(PeptideRecord(peptide=variant, is_decoy=False, mass=mass))
                    
                    # Construct decoy by reversing the target variant (mass is invariant under reversal)
                    reversed_variant = self._reverse_peptide(variant)
                    if reversed_variant not in target_set_all:
                        target_set_all.add(reversed_variant)  # Prevent duplicate decoys
                        all_records.append(PeptideRecord(peptide=reversed_variant, is_decoy=True, mass=mass))
        
        if not all_records:
            raise ValueError("PeptideDataset was initialized with zero valid peptides.")
        
        # Step 3: sort all records by mass
        if self.show_progress:
            print("Sorting peptides by mass...")
        all_records.sort(key=lambda r: r.mass)
        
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
