"""
Logits processors for de novo peptide sequencing, such as precursor mass constraints.
"""
import torch
from transformers.generation import LogitsProcessor
from src.utils.constants import IDX_TO_AA, RESIDUE_MASSES, PROTON, H2O


class MassConstrainedLogitsProcessor(LogitsProcessor):
    """
    Mask tokens during beam search whose addition would exceed the precursor neutral mass.

    Ensures the cumulative residue mass of generated sequences does not exceed the
    precursor neutral mass (within tolerance), while always permitting [EOS] for valid
    sequence termination. Integrates directly with Hugging Face ``generate`` via logits masking.
    """

    def __init__(self, precursor: torch.Tensor, num_beams: int, vocab_size: int,
                 eos_token_id: int, mass_tolerance_da: float = 0.5):
        """
        Args:
            precursor: Tensor of shape (batch_size, 2) containing [precursor_mz, precursor_charge].
            num_beams: Number of beams for beam search.
            vocab_size: Vocabulary size.
            eos_token_id: Token ID of [EOS], which is never masked.
            mass_tolerance_da: Mass tolerance in Daltons to avoid premature masking of the final residue.
        """
        self.precursor = precursor
        self.num_beams = num_beams
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.mass_tolerance_da = mass_tolerance_da
        # Residue mass per vocabulary token (0.0 for special tokens)
        self._token_masses = self._build_token_masses(vocab_size)

    def _build_token_masses(self, vocab_size: int) -> torch.Tensor:
        masses = []
        for i in range(vocab_size):
            aa = IDX_TO_AA.get(i, "")
            m = RESIDUE_MASSES.get(aa, 0.0) if isinstance(aa, str) else 0.0
            masses.append(m)
        return torch.tensor(masses, dtype=torch.float32)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        device = scores.device
        precursor = self.precursor.to(device)
        token_masses = self._token_masses.to(device)
        batch_size = precursor.size(0)
        # Precursor neutral residue mass (excluding terminal H2O): mz * z - z * PROTON - H2O
        mz, charge = precursor[:, 0], precursor[:, 1]
        target_mass = mz * charge - PROTON * charge - H2O
        target_mass = target_mass.unsqueeze(1).expand(-1, self.num_beams).reshape(-1)
        # Cumulative mass of tokens generated so far (one beam per row of input_ids)
        mass_per_pos = token_masses[input_ids.clamp(0, self.vocab_size - 1)]
        current_mass = mass_per_pos.sum(dim=1)
        remaining = target_mass - current_mass + self.mass_tolerance_da
        # Mask non-EOS tokens whose mass exceeds remaining budget
        token_masses_broadcast = token_masses.unsqueeze(0)
        remaining_broadcast = remaining.unsqueeze(1)
        over_mass = token_masses_broadcast > remaining_broadcast
        only_allow_eos = remaining < 0
        not_eos = (torch.arange(self.vocab_size, device=device) != self.eos_token_id).unsqueeze(0)
        mask = (only_allow_eos.unsqueeze(1) & not_eos) | ((~only_allow_eos.unsqueeze(1)) & over_mass & not_eos)
        scores = scores.masked_fill(mask, float("-inf"))
        return scores
