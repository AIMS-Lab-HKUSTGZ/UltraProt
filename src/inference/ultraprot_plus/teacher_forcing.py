"""Frozen candidate conditional likelihood, matching UltraProt native decoding.

Never use the training loss: it applies label smoothing and batch reduction.
No beam selection, mass-logit processor, target/decoy label or learned reweighter
is involved in this evidence provider.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TokenizedCandidate:
    token_ids: tuple[int, ...]
    status: str
    canonical_peptide: str | None


def tokenize_candidate(peptide: str, vocabulary: dict[str, int], cysteine_mode: str,
                       max_peptide_tokens: int = 50) -> TokenizedCandidate:
    if cysteine_mode not in {"free", "carbamidomethyl"}:
        raise ValueError("An explicit cysteine chemistry convention is required")
    if not isinstance(peptide, str) or not peptide or peptide != peptide.strip():
        return TokenizedCandidate((), "invalid_peptide", None)
    # Only equivalent, explicit supported modifications are rewritten.
    text = re.sub(r"C\[\+57\.02146\d*\]", "C(carbamidomethyl)", peptide)
    text = re.sub(r"M\[\+15\.99491\d*\]", "M(ox)", text)
    allowed = sorted((x for x in vocabulary if not x.startswith("[")), key=lambda x: (-len(x), x))
    ids, canonical, position, has_residue = [], [], 0, False
    while position < len(text):
        # Bare C is not automatically CAM in an immune/free-C sample.
        if text[position] == "C" and (position + 1 == len(text) or text[position + 1] not in "(["):
            token = "C(carbamidomethyl)" if cysteine_mode == "carbamidomethyl" else "C"
            consumed = 1
            if token not in vocabulary:
                return TokenizedCandidate((), "unsupported_free_cysteine", None)
        else:
            token = next((x for x in allowed if text.startswith(x, position)), None)
            if token is None:
                return TokenizedCandidate((), f"unsupported_token_at_{position}", None)
            consumed = len(token)
        if token == "I":
            token = "L"  # Same I/L convention as native UltraProt inference.
        if token.startswith("(") and has_residue:
            return TokenizedCandidate((), "unsupported_internal_terminal_modification", None)
        has_residue |= bool(re.match(r"[A-Z]", token))
        if token not in vocabulary or vocabulary[token] == vocabulary["[PAD]"]:
            return TokenizedCandidate((), "unsupported_vocabulary_token", None)
        ids.append(vocabulary[token])
        canonical.append(token)
        position += consumed
    if not has_residue:
        return TokenizedCandidate((), "no_amino_acid_residue", None)
    ids.append(vocabulary["[EOS]"])
    if len(ids) > max_peptide_tokens:
        return TokenizedCandidate((), "sequence_too_long_not_truncated", None)
    return TokenizedCandidate(tuple(ids), "ok", "".join(canonical))


def reduce_token_logps(logits: torch.Tensor, input_ids: torch.Tensor,
                      attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """[DEC] predicts token 1; final residue predicts EOS; PAD/DEC not counted."""
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("Logits/token/mask shapes do not align")
    valid = attention_mask[:, 1:].bool()
    token_logp = logits[:, :-1].float().log_softmax(-1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    token_logp = token_logp.masked_fill(~valid, 0.)
    count = valid.sum(-1)
    if (count <= 0).any():
        raise ValueError("No scored tokens")
    total = token_logp.sum(-1)
    mean = total / count
    eos = token_logp.gather(1, (count - 1)[:, None]).squeeze(-1)
    return total, mean, count, eos


class TeacherForcingScorer:
    def __init__(self, model, vocabulary: dict[str, int], candidate_batch_size: int = 64,
                 max_peptide_tokens: int = 50):
        for name in ["[PAD]", "[DEC]", "[EOS]", "L"]:
            if name not in vocabulary:
                raise ValueError(f"Missing required vocabulary token: {name}")
        if candidate_batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.model = model.eval().requires_grad_(False)
        self.vocabulary = vocabulary
        self.batch_size = candidate_batch_size
        self.max_peptide_tokens = max_peptide_tokens

    @torch.inference_mode()
    def score(self, spectrum: torch.Tensor, spectrum_mask: torch.Tensor, precursor: torch.Tensor,
              peptides: list[str], spectrum_indices: list[int], cysteine_modes: list[str]) -> list[dict]:
        if len(peptides) != len(spectrum_indices) or len(peptides) != len(cysteine_modes):
            raise ValueError("Candidate arrays do not align")
        if any(i < 0 or i >= len(spectrum) for i in spectrum_indices):
            raise ValueError("Candidate references an absent encoded spectrum")
        self.model.eval()
        tokenized = [tokenize_candidate(p, self.vocabulary, c, self.max_peptide_tokens)
                     for p, c in zip(peptides, cysteine_modes)]
        records = [{"tf_mean_logp": None, "tf_sum_logp": None, "tf_token_count": 0,
                    "tf_eos_logp": None, "tf_status": t.status} for t in tokenized]
        valid = [i for i, t in enumerate(tokenized) if t.status == "ok"]
        if not valid:
            return records
        # A spectrum is encoded once per call, then reused for every candidate.
        memory, memory_mask, _ = self.model.spectrum_encoder(spectrum, spectrum_mask, precursor)
        device = memory.device
        for first in range(0, len(valid), self.batch_size):
            rows = valid[first:first + self.batch_size]
            width = max(len(tokenized[i].token_ids) for i in rows) + 1
            capacity = self.model.pep_decoder.config.max_position_embeddings
            if width > capacity:
                raise ValueError("Candidate exceeds decoder position capacity; no silent truncation")
            sequences = []
            for i in rows:
                sequence = [self.vocabulary["[DEC]"], *tokenized[i].token_ids]
                sequences.append(sequence + [self.vocabulary["[PAD]"]] * (width - len(sequence)))
            # One host-to-device token transfer for the entire candidate batch.
            # Actual candidate tokens can never be PAD (strict tokenizer above).
            ids = torch.tensor(sequences, dtype=torch.long, device=device)
            mask = ids != self.vocabulary["[PAD]"]
            indices = torch.tensor([spectrum_indices[i] for i in rows], dtype=torch.long, device=device)
            # Match native generation's input_ids pathway, not pre-embedded inputs
            # or the training helper's smoothed, reduced loss.
            result = self.model.pep_decoder(input_ids=ids, attention_mask=mask,
                encoder_hidden_states=memory[indices], encoder_attention_mask=memory_mask[indices],
                use_cache=False, return_dict=True, is_decoder=True)
            total, mean, count, eos = reduce_token_logps(result.logits, ids, mask)
            if not torch.isfinite(total).all() or not torch.isfinite(mean).all():
                raise RuntimeError("Nonfinite teacher-forced likelihood")
            # Copy once per vector, not four synchronizing GPU .item() calls
            # per candidate. This changes transport only, not the score formula.
            totals, means, counts, eos_values = (t.cpu().tolist() for t in (total, mean, count, eos))
            for j, i in enumerate(rows):
                records[i] = {"tf_mean_logp": means[j], "tf_sum_logp": totals[j],
                    "tf_token_count": counts[j], "tf_eos_logp": eos_values[j], "tf_status": "ok"}
        return records
