import torch
import numpy as np
from typing import List, Dict


class PeptideMetricsCalculator:
    """Utility class for decoding peptide token sequences and extracting candidate confidence scores."""
    def __init__(self, idx2aa: Dict[int, str], eos_token: str = "[EOS]", pad_token: str = "[PAD]"):
        self.idx2aa = idx2aa
        self.eos_token = eos_token
        self.pad_token = pad_token
        
        self.eos_idx = self._get_special_token_idx(eos_token)
        self.pad_idx = self._get_special_token_idx(pad_token)

    def _get_special_token_idx(self, token: str) -> int:
        """Return the index of a special token, or -1 if not found."""
        for idx, aa in self.idx2aa.items():
            if aa == token:
                return idx
        return -1

    def _token_to_aa(self, token_sequence) -> List[str]:
        """Convert a token sequence to a list of amino acid symbols, truncating at EOS or PAD."""
        # Convert input to a Python list
        if isinstance(token_sequence, torch.Tensor):
            tokens = token_sequence.cpu().numpy().tolist()
        else:
            tokens = list(token_sequence)  # Ensure list representation
        
        aa_list = []
        for token in tokens:
            token_int = int(token)
            # Stop immediately upon encountering EOS or PAD
            if token_int == self.eos_idx or token_int == self.pad_idx:
                break
            # Model control tokens are not residues in the reported peptide.
            residue = self.idx2aa.get(token_int, "")
            if residue and residue not in {"[CLS]", "[DEC]", "[ENC]", "[MASK]"}:
                aa_list.append(residue)
        return aa_list

    @staticmethod
    def _aa_to_peptide(aa_list: List[str]) -> str:
        """Concatenate a list of amino acid symbols into a peptide string."""
        return "".join(aa_list)

    def get_candidate_confidence(self, candidate: Dict) -> float:
        """Extract candidate confidence score (higher indicates greater confidence)."""
        total_score = candidate.get("total_score", -np.inf)
        
        # Convert tensor scalar to Python float
        if isinstance(total_score, torch.Tensor):
            total_score = total_score.item()
        
        # Convert negative log-likelihood/score to positive magnitude
        return -total_score if total_score < 0 else total_score