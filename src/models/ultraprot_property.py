from typing import Dict, Optional
import torch
import torch.nn as nn
from .ultraprot import UltraProt
from .med import BertConfig, BertModel
from .mass_model import MassEncoder
from src.utils.constants import AA_TO_IDX, ACT_TO_IDX

class UltraProtProperty(nn.Module):
    """
    Peptide property prediction model built on pretrained UltraProt.

    Predicts retention time (RT) or collisional cross-section (CCS) from peptide
    sequences and optional precursor charge states.
    """
    
    def __init__(
        self,
        base_model: Optional[UltraProt] = None,
        hidden_size: int = 768,
        med_config: Optional[dict] = None,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        
        if base_model is not None:
            self.base_encoder = base_model.pep_encoder
        else:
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
        self.charge_encoder = nn.Embedding(10, hidden_size)
        
        # Attention Sum
        self.attention_sum = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(), 
            nn.Dropout(dropout * 0.5),  
            nn.Linear(hidden_size, 1),
        )

        # Prediction head
        self.property_head = nn.Sequential(
            nn.LayerNorm(hidden_size), 
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(), 
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

    def encode_peptide(
        self,
        peptide_token: torch.Tensor,
        peptide_mask: torch.Tensor,
    ):

        peptide_token_cls = torch.hstack((
            torch.full_like(peptide_token[:, :1], AA_TO_IDX.get("[CLS]")),
            peptide_token
        ))
        
        peptide_mask_cls = torch.hstack((
            torch.ones_like(peptide_mask[:, :1], dtype=torch.bool),
            peptide_mask
        ))
        
        peptide_output = self.base_encoder(
            peptide_token_cls,
            attention_mask=peptide_mask_cls,
            return_dict=True,
            mode='pep'
        )
        
        return peptide_output.last_hidden_state, peptide_mask_cls


    def forward(
        self,
        peptide_token: torch.Tensor,
        peptide_mask: torch.Tensor,
        charge: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Run forward pass and return predicted property values.

        Follows the native UltraProt peptide encoding scheme:
        1. Prepend a [CLS] token to the peptide sequence.
        2. Encode the peptide sequence with the base encoder.
        3. If charge is provided, prepend its embedding token to the hidden states.
        4. Aggregate all tokens (including the charge token) via attention-weighted pooling.
        """
        # Encode peptide using the native UltraProt encoding scheme
        all_features, full_mask = self.encode_peptide(peptide_token, peptide_mask)
        
        if charge is not None:
            charge_clamped = torch.clamp(charge.long() - 1, 0, 9)  # [batch_size]
            charge_features = self.charge_encoder(charge_clamped)  # [batch_size, hidden_size]
            charge_features = charge_features.unsqueeze(1)  # [batch_size, 1, hidden_size]
            
            all_features = torch.cat([charge_features, all_features], dim=1)  # [batch_size, seq_len+2, hidden_size]

            charge_mask = torch.ones(
                full_mask.shape[0], 1, 
                dtype=torch.bool, 
                device=full_mask.device
            )  # [batch_size, 1]
            full_mask = torch.cat([charge_mask, full_mask], dim=1)  # [batch_size, seq_len+2]
        
        attention_weights = self.attention_sum(all_features)
        attention_weights = attention_weights.squeeze(-1)
        attention_weights = attention_weights.masked_fill(~full_mask, float('-inf'))
        attention_weights = torch.softmax(attention_weights, dim=1)
        features = (all_features * attention_weights.unsqueeze(-1)).sum(dim=1)
        property_pred = self.property_head(features).squeeze(-1)
        
        return {'property_pred': property_pred}


class UltraProtSpectrumPredictor(nn.Module):
    """
    Fragment spectrum intensity prediction model built on pretrained UltraProt.

    Takes peptide sequence, precursor (m/z, charge), and activation type as input,
    and outputs binned intensity predictions of shape [mz_bins].
    """

    def __init__(
        self,
        base_model: Optional[UltraProt] = None,
        hidden_size: int = 768,
        min_mz: float = 50.0,
        max_mz: float = 2000.0,
        bin_size: float = 0.1,
        med_config: Optional[dict] = None,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()

        if base_model is not None:
            self.base_encoder = base_model.pep_encoder
        else:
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
        self.mz_bins = int((max_mz - min_mz) / bin_size)

        self.precursor_mz_encoder = MassEncoder(hidden_size)
        self.charge_encoder = nn.Embedding(10, hidden_size)
        self.act_type_encoder = nn.Embedding(len(ACT_TO_IDX), hidden_size)
        self.meta_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.attention_sum = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, 1),
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, self.mz_bins),
            nn.Sigmoid(),
        )

    def encode_peptide(
        self,
        peptide_token: torch.Tensor,
        peptide_mask: torch.Tensor,
    ):
        peptide_token_cls = torch.hstack((
            torch.full_like(peptide_token[:, :1], AA_TO_IDX.get("[CLS]")),
            peptide_token
        ))
        peptide_mask_cls = torch.hstack((
            torch.ones_like(peptide_mask[:, :1], dtype=torch.bool),
            peptide_mask
        ))
        peptide_output = self.base_encoder(
            peptide_token_cls,
            attention_mask=peptide_mask_cls,
            return_dict=True,
            mode='pep'
        )
        return peptide_output.last_hidden_state, peptide_mask_cls

    def forward(
        self,
        peptide_token: torch.Tensor,
        peptide_mask: torch.Tensor,
        precursor: torch.Tensor,
        act_type: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        all_features, full_mask = self.encode_peptide(peptide_token, peptide_mask)
        attention_weights = self.attention_sum(all_features).squeeze(-1)
        attention_weights = attention_weights.masked_fill(~full_mask, float("-inf"))
        attention_weights = torch.softmax(attention_weights, dim=1)
        peptide_vec = (all_features * attention_weights.unsqueeze(-1)).sum(dim=1)

        precursor_mz = precursor[:, 0:1]
        precursor_charge = torch.clamp(precursor[:, 1].long() - 1, 0, 9)
        precursor_mz_emb = self.precursor_mz_encoder(precursor_mz)
        charge_emb = self.charge_encoder(precursor_charge)
        act_emb = self.act_type_encoder(act_type.long())
        meta_vec = self.meta_proj(precursor_mz_emb + charge_emb + act_emb)

        gate = torch.sigmoid(meta_vec)
        fused = peptide_vec * gate + meta_vec

        intensity_predictions = self.output_head(fused)
        return {"intensity_predictions": intensity_predictions}
