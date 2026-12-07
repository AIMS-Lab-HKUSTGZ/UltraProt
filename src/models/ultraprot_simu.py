from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from .ultraprot import UltraProt
from .mass_model import MassEncoder
from .med import BertConfig, BertModel
from src.utils.constants import ACT_TO_IDX, AA_TO_IDX


class UltraProtSimu(nn.Module):
    """Tandem mass spectrum simulation model built on pretrained UltraProt."""
    
    def __init__(
        self,
        base_model: Optional[UltraProt] = None,
        hidden_size: int = 768,
        min_mz: float = 50.0,
        max_mz: float = 2000.0,
        bin_size: float = 0.1,
        max_len: int = 50,
        max_by_charge: int = 3,
        neutral_loss_types: Optional[list[str]] = None,
        med_config: Optional[dict] = None,
        dropout: float = 0.1,
        **kwargs,
    ):
        """
        Initialize the spectrum simulation model.

        Args:
            base_model: Optional pretrained UltraProt model from which to reuse ``pep_encoder``.
            hidden_size: Transformer hidden dimension.
            min_mz: Minimum m/z value.
            max_mz: Maximum m/z value.
            bin_size: m/z bin width.
            med_config: MED encoder configuration used when ``base_model`` is None.
        """
        super().__init__()

        # Select or initialize the peptide encoder
        if base_model is not None:
            self.base_encoder = base_model.pep_encoder
        else:
            # Initialize encoder from config
            if med_config is None:
                med_config = {
                    "hidden_size": hidden_size,
                    "num_hidden_layers": 12,
                    "num_attention_heads": 12,
                    "intermediate_size": 3072,
                }
            med_cfg = dict(med_config)
            if "layer_norm_eps" in med_cfg:
                med_cfg["layer_norm_eps"] = float(med_cfg["layer_norm_eps"])
            encoder_config = BertConfig(**med_cfg)
            encoder_config.vocab_size = len(AA_TO_IDX)
            encoder_config.add_cross_attention = False
            self.base_encoder = BertModel(encoder_config, add_pooling_layer=False)
        
        self.hidden_size = hidden_size
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.bin_size = bin_size
        self.max_len = max_len
        self.max_by_charge = max_by_charge
        self.neutral_loss_types = neutral_loss_types or ["None", "H2O", "NH3"]
        self.by_per_pos = 2 * self.max_by_charge * len(self.neutral_loss_types)
        self.by_vector_dim = max(0, (self.max_len - 1) * self.by_per_pos)
        
        # Metadata token embeddings prepended to the peptide sequence
        # Encode continuous precursor m/z via MassEncoder
        self.precursor_mz_encoder = MassEncoder(hidden_size)
        # Encode discrete precursor charge and activation type via embeddings
        self.charge_encoder = nn.Embedding(10, hidden_size)
        self.act_type_encoder = nn.Embedding(len(ACT_TO_IDX), hidden_size)
        # Encode continuous normalized collision energy (NCE) via MassEncoder
        self.nce_encoder = MassEncoder(hidden_size)

        # Encoded metadata features already match hidden_size; BERT embeddings
        # automatically apply positional embeddings, LayerNorm, and Dropout.

        # Attention pooling over peptide residue positions ([PEP1] ... [PEPN])
        self.peptide_pooler = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

        # Output head with bottleneck projection and residual connections
        self.residual_proj = nn.Linear(hidden_size, hidden_size // 2)

        # First projection layer: reduce dimension to hidden_size // 2
        self.output_proj1 = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Second projection layer with residual connection
        self.output_proj2 = nn.Sequential(
            nn.LayerNorm(hidden_size // 2),
            nn.Linear(hidden_size // 2, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Output projection to fragment ion intensity vector
        self.output_head = nn.Sequential(
            nn.Linear(hidden_size // 2, self.by_vector_dim),
            nn.Sigmoid(),
        )

    def encode_peptide_with_meta(
        self,
        peptide_token: torch.Tensor,
        peptide_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        precursor_charge: torch.Tensor,
        act_type: torch.Tensor,
        nce: torch.Tensor,
    ):
        """
        Encode peptide sequence with metadata tokens prepended.

        Sequence layout: [MZ] [CHARGE] [ACT] [NCE] [PEP1] [PEP2] ... [PEPN]
        """
        batch_size = peptide_token.size(0)

        # 1. Encode metadata attributes as individual tokens
        # Precursor m/z
        precursor_mz_emb = self.precursor_mz_encoder(precursor_mz)  # (B, H)
        precursor_mz_token = precursor_mz_emb.unsqueeze(1)  # (B, 1, H)

        # Charge
        charge_clamped = torch.clamp(precursor_charge.long() - 1, 0, 9)
        charge_token = self.charge_encoder(charge_clamped).unsqueeze(1)  # (B, 1, H)

        # Activation Type
        act_token = self.act_type_encoder(act_type.long()).unsqueeze(1)  # (B, 1, H)

        # NCE (continuous scalar per sample; reshape (B,) -> (B, 1) for MassEncoder)
        nce = nce.unsqueeze(1)  # (B,) -> (B, 1)
        nce_emb = self.nce_encoder(nce)  # (B, H)
        nce_token = nce_emb.unsqueeze(1)  # (B, 1, H)

        # 2. Compute peptide token embeddings
        peptide_embeddings = self.base_encoder.embeddings(
            input_ids=peptide_token,
            position_ids=None,
        )  # (B, L, H)

        # 3. Concatenate: [MZ] [CHARGE] [ACT] [NCE] [PEP1] [PEP2] ...
        full_embeddings = torch.cat([
            precursor_mz_token,  # [MZ]
            charge_token,         # [CHARGE]
            act_token,            # [ACT]
            nce_token,            # [NCE]
            peptide_embeddings,   # [PEP1] ... [PEPN]
        ], dim=1)  # (B, 4+L, H)

        # 4. Build combined attention mask
        meta_mask = torch.ones((batch_size, 4), dtype=torch.bool, device=peptide_mask.device)
        full_attention_mask = torch.cat([
            meta_mask,     # [MZ] [CHARGE] [ACT] [NCE]
            peptide_mask,  # [PEP1] ... [PEPN]
        ], dim=1)  # (B, 4+L)

        # 5. Encode combined sequence with the BERT backbone
        peptide_output = self.base_encoder(
            inputs_embeds=full_embeddings,
            attention_mask=full_attention_mask,
            return_dict=True,
            mode='pep'
        )

        return peptide_output.last_hidden_state, full_attention_mask

    def forward(
        self,
        peptide_token: torch.Tensor,
        peptide_mask: torch.Tensor,
        precursor: torch.Tensor,
        act_type: torch.Tensor,
        nce: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Run forward pass to predict b/y fragment ion intensities.

        Pipeline:
        1. Prepend metadata tokens (including NCE) for early fusion in the BERT encoder.
        2. Slice out peptide residue representations [PEP1] ... [PEPN] (skipping metadata tokens).
        3. Aggregate residue representations via attention pooling.
        4. Predict the full b/y fragment ion intensity vector through the residual head.
        """
        precursor_mz = precursor[:, 0:1]  # (B, 1)
        precursor_charge = precursor[:, 1]  # (B,)

        # Encode sequence with prepended metadata tokens
        # all_features shape: (B, 4+L, H), where the first 4 tokens are [MZ], [CHARGE], [ACT], [NCE]
        all_features, full_mask = self.encode_peptide_with_meta(
            peptide_token, peptide_mask,
            precursor_mz, precursor_charge, act_type, nce
        )

        # Extract peptide residue features (skip the 4 metadata tokens)
        peptide_features = all_features[:, 4:, :]  # (B, L, H)

        # Aggregate peptide residue features via attention pooling
        attention_scores = self.peptide_pooler(peptide_features).squeeze(-1)  # (B, L)
        attention_scores = attention_scores.masked_fill(~peptide_mask, float("-inf"))
        attention_weights = torch.softmax(attention_scores, dim=1)  # (B, L)

        # Compute attention-weighted sum across peptide positions
        peptide_feature = (peptide_features * attention_weights.unsqueeze(-1)).sum(dim=1)  # (B, H)

        # Output head (bottleneck projection with residual connections)
        x = self.output_proj1(peptide_feature)  # (B, H//2)
        residual = self.residual_proj(peptide_feature)  # (B, H//2)
        x = x + residual  # Residual connection 1
        x = self.output_proj2(x)  # (B, H//2)
        x = x + residual  # Residual connection 2

        # Predict full b/y fragment ion intensity vector
        intensity_predictions = self.output_head(x)
        
        return {
            'intensity_predictions': intensity_predictions,
        }
