from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .med import BertConfig, BertModel, BertLMHeadModel
from .mass_model import SpectrumEncoder
from peft import PeftModel, PeftConfig
from src.utils.constants import AA_TO_IDX, IDX_TO_AA
from src.utils.logits_processors import MassConstrainedLogitsProcessor


class UltraProt(nn.Module):
    def __init__(self, med_config, embed_dim=256, max_charge=10, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        # Ensure numeric hyperparameters are floats
        med_cfg = dict(med_config)
        if "layer_norm_eps" in med_cfg:
            med_cfg["layer_norm_eps"] = float(med_cfg["layer_norm_eps"])

        # Bidirectional encoder does not use cross-attention (decoder enables it below)
        encoder_config = BertConfig(**med_cfg)
        encoder_config.vocab_size = len(AA_TO_IDX)
        encoder_config.add_cross_attention = False

        # Encoder components
        self.spectrum_encoder = SpectrumEncoder(config=encoder_config, max_charge=max_charge)
        self.pep_encoder = BertModel(encoder_config, add_pooling_layer=False)

        # Projection layers
        self.spectrum_proj = nn.Sequential(
            nn.Linear(encoder_config.hidden_size, encoder_config.hidden_size),
            nn.ReLU(),
            nn.Linear(encoder_config.hidden_size, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )
        self.pep_proj = nn.Sequential(
            nn.Linear(encoder_config.hidden_size, encoder_config.hidden_size),
            nn.ReLU(),
            nn.Linear(encoder_config.hidden_size, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )

        # Decoder
        decoder_config = BertConfig(**med_cfg)
        decoder_config.is_decoder = True
        decoder_config.add_cross_attention = True
        self.pep_decoder = BertLMHeadModel(config=decoder_config)

        # Weight tying
        self._tie_weights()

    def _tie_weights(self):
        """Tie encoder and decoder weights."""
        self.pep_decoder.bert.embeddings.word_embeddings = self.pep_encoder.embeddings.word_embeddings
        for enc_layer, dec_layer in zip(
            self.pep_encoder.encoder.layer,
            self.pep_decoder.bert.encoder.layer
        ):
            dec_layer.attention.self = enc_layer.attention.self

    def encode_spectrum(self, spectrum, spectrum_mask, precursor):
        """Encode tandem mass spectrum data."""
        spectrum_embeds, spectrum_embeds_mask, precursor_emds = self.spectrum_encoder(
            spectrum, spectrum_mask, precursor
        )
        spectrum_feat = F.normalize(self.spectrum_proj(spectrum_embeds[:, 0, :]), dim=-1)
        return spectrum_embeds, spectrum_embeds_mask, precursor_emds, spectrum_feat

    def encode_peptide(self, peptide_token, peptide_mask):
        """Encode peptide sequence with a prepended [CLS] token."""
        # Prepend [CLS] token to peptide sequence
        peptide_token_cls = torch.hstack((
            torch.full_like(peptide_token[:, :1], AA_TO_IDX.get("[CLS]")),
            peptide_token
        ))

        # Adjust attention mask accordingly
        peptide_mask_cls = torch.hstack((
            torch.ones_like(peptide_mask[:, :1], dtype=torch.bool),
            peptide_mask
        ))

        # Encode peptide sequence
        peptide_output = self.pep_encoder(
            peptide_token_cls,
            attention_mask=peptide_mask_cls,
            return_dict=True,
            mode='pep'
        )

        # Extract [CLS] token representation and project
        pep_feat = F.normalize(
            self.pep_proj(peptide_output.last_hidden_state[:, 0, :]),
            dim=-1
        )

        return peptide_output.last_hidden_state, pep_feat

    def compute_lm_logits(self, spectrum_embeds, spectrum_mask, 
                         peptide_token, peptide_mask, precursor_emds):
        """Compute language modeling logits and cross-entropy loss."""
        # Prepare decoder inputs
        peptide_token_dec = torch.hstack((
            torch.full_like(peptide_token[:, :1], AA_TO_IDX.get("[DEC]")),
            peptide_token
        ))
        peptide_mask_dec = torch.hstack((
            torch.ones_like(peptide_mask[:, :1], dtype=torch.bool),
            peptide_mask
        ))

        # Prepare target labels
        labels = peptide_token_dec.clone()
        labels[labels == 0] = -100  # Ignore padding tokens

        inputs_embeds = self.pep_decoder.bert.embeddings(peptide_token_dec)

        # Decoder forward pass
        decoder_output = self.pep_decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=peptide_mask_dec,
            encoder_hidden_states=spectrum_embeds,
            encoder_attention_mask=spectrum_mask,
            labels=labels,
            return_dict=True
        )

        return decoder_output.logits, decoder_output.loss

    def forward(self, spectrum, precursor, spectrum_mask, peptide_token, peptide_mask):
        """Forward pass returning spectrum and peptide representations."""
        # Encode spectrum
        spectrum_embeds, spectrum_embeds_mask, precursor_emds, spectrum_feat = self.encode_spectrum(
            spectrum, spectrum_mask, precursor
        )

        # Encode peptide
        peptide_output, pep_feat = self.encode_peptide(
            peptide_token, peptide_mask
        )

        return {
            'spectrum_embeds': spectrum_embeds,
            'spectrum_embeds_mask': spectrum_embeds_mask,
            'precursor_emds': precursor_emds,
            'spectrum_feat': spectrum_feat,
            'peptide_token': peptide_token,
            'peptide_mask': peptide_mask,
            'peptide_feat': peptide_output,
            'pep_feat': pep_feat,
        }


    def denovo_infer(self, precursor, spectrum, spectrum_mask, max_length=50, beams=5):
        # 1. Encode spectrum and precursor information
        spectrum_embeds, spectrum_embeds_mask, precursor_emds = self.spectrum_encoder(
            spectrum, spectrum_mask, precursor
        )
        batch_size = spectrum_embeds.size(0)  # Original batch size

        # 2. Generate candidate sequences via beam search (num_return_sequences=beams)
        generate_output = self.pep_decoder.generate(
            encoder_hidden_states=spectrum_embeds,
            encoder_attention_mask=spectrum_embeds_mask,
            max_length=max_length,
            num_beams=beams,
            num_return_sequences=beams,
            early_stopping=True,
            pad_token_id=AA_TO_IDX.get("[PAD]", 0),
            bos_token_id=AA_TO_IDX.get("[DEC]"),
            eos_token_id=AA_TO_IDX.get("[EOS]"),
            return_dict_in_generate=True,
            output_scores=True,
        )

        # Generated sequence shape: (batch_size * beams, seq_len)
        generated_sequences = generate_output.sequences
        # Total log-probability score per sequence
        sequence_scores = generate_output.sequences_scores

        # 3. Compute per-token transition scores
        transition_scores = self.pep_decoder.compute_transition_scores(
            sequences=generated_sequences,
            scores=generate_output.scores,
            beam_indices=generate_output.beam_indices if beams > 1 else None,
            normalize_logits=False,
        )

        input_length = 1

        # 4. Group top-k candidates by original batch item
        topk_results = []
        for batch_idx in range(batch_size):
            # Index range for candidates of the current sample
            start_idx = batch_idx * beams
            end_idx = start_idx + beams

            # Slice sequences and scores for the current sample
            batch_sequences = generated_sequences[start_idx:end_idx]
            batch_total_scores = sequence_scores[start_idx:end_idx]
            batch_step_scores = transition_scores[start_idx:end_idx]

            # Format candidate details (excluding the prompt token)
            candidates = []
            for seq, total_score, step_scores in zip(batch_sequences, batch_total_scores, batch_step_scores):
                generated_part = seq[input_length:]  # Exclude prompt token
                generated_step_scores = step_scores[: len(generated_part)]  # Corresponding per-token scores
                candidates.append({
                    "sequence": generated_part,  # Generated peptide token IDs
                    "total_score": torch.exp(total_score),  # Sequence probability score
                    "step_scores": torch.exp(generated_step_scores).tolist()  # Per-token probability scores
                })

            topk_results.append(candidates)

        return topk_results, generated_sequences

    def denovo_infer_with_mass_constraint(
        self, precursor, spectrum, spectrum_mask, max_length=50, beams=5, mass_tolerance_da=0.5
    ):
        """
        Precursor-mass-constrained de novo sequencing via beam search.

        Masks candidate tokens whose cumulative mass exceeds the precursor neutral mass
        using Hugging Face ``generate`` with ``MassConstrainedLogitsProcessor``, matching
        the return format of ``denovo_infer``.
        """
        spectrum_embeds, spectrum_embeds_mask, _ = self.spectrum_encoder(
            spectrum, spectrum_mask, precursor
        )
        batch_size = spectrum_embeds.size(0)
        pad_id = AA_TO_IDX.get("[PAD]", 0)
        bos_id = AA_TO_IDX.get("[DEC]")
        eos_id = AA_TO_IDX.get("[EOS]")
        vocab_size = self.pep_decoder.config.vocab_size
        mass_processor = MassConstrainedLogitsProcessor(
            precursor=precursor,
            num_beams=beams,
            vocab_size=vocab_size,
            eos_token_id=eos_id,
            mass_tolerance_da=mass_tolerance_da,
        )
        generate_output = self.pep_decoder.generate(
            encoder_hidden_states=spectrum_embeds,
            encoder_attention_mask=spectrum_embeds_mask,
            max_length=max_length,
            num_beams=beams,
            num_return_sequences=beams,
            early_stopping=True,
            pad_token_id=pad_id,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            logits_processor=[mass_processor],
            return_dict_in_generate=True,
            output_scores=True,
        )
        generated_sequences = generate_output.sequences
        sequence_scores = generate_output.sequences_scores
        transition_scores = self.pep_decoder.compute_transition_scores(
            sequences=generated_sequences,
            scores=generate_output.scores,
            beam_indices=generate_output.beam_indices if beams > 1 else None,
            normalize_logits=False,
        )
        input_length = 1
        topk_results = []
        for batch_idx in range(batch_size):
            start_idx = batch_idx * beams
            end_idx = start_idx + beams
            batch_sequences = generated_sequences[start_idx:end_idx]
            batch_total_scores = sequence_scores[start_idx:end_idx]
            batch_step_scores = transition_scores[start_idx:end_idx]
            candidates = []
            for seq, total_score, step_scores in zip(
                batch_sequences, batch_total_scores, batch_step_scores
            ):
                generated_part = seq[input_length:]
                generated_step_scores = step_scores[: len(generated_part)]
                candidates.append({
                    "sequence": generated_part,
                    "total_score": torch.exp(total_score),
                    "step_scores": torch.exp(generated_step_scores).tolist(),
                })
            topk_results.append(candidates)
        return topk_results, generated_sequences


class UltraProtPeftModel(PeftModel):
    def __init__(self, model: torch.nn.Module, peft_config: PeftConfig, adapter_name: str = "default", **kwargs):
        super().__init__(model, peft_config, adapter_name,** kwargs)

    def forward(
        self,
        spectrum,
        precursor,
        spectrum_mask,
        peptide_token,
        peptide_mask,
        **kwargs,
    ):
        peft_config = self.active_peft_config
        if not peft_config.is_prompt_learning:
            with self._enable_peft_forward_hooks(** kwargs):
                kwargs = {k: v for k, v in kwargs.items() if k not in self.special_peft_forward_args}
                return self.base_model(
                    spectrum=spectrum,
                    precursor=precursor,
                    spectrum_mask=spectrum_mask,
                    peptide_token=peptide_token,
                    peptide_mask=peptide_mask,
                    **kwargs,
                )
        else:
            raise NotImplementedError("Prompt learning not implemented for this custom model")