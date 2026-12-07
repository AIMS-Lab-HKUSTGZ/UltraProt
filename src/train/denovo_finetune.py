import math
import pytorch_lightning as pl
import torch
from src.utils.constants import AA_TO_IDX
from src.utils.recorder import Recorder

class DenovoTrainModule(pl.LightningModule):
    def __init__(self, model, queue_size=57600 * 8, learning_rate=1e-5, lr_scale = 10, learnable_temp = False,
                 weight_decay=0.01, temp_init=0.07, temp_min=0.01, temp_max=0.5, warmup_step=1000, decay_epoch=20, max_len = 50, **kwargs):
        super().__init__()
        self.model = model
        # optimizer
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.queue_size = queue_size
        self.warmup_step = warmup_step
        self.decay_epoch = decay_epoch
        self.lr_scale = lr_scale

        # Metric recorders
        recorder_configs = [
            ('lr_recorder', 'lr', True),
            ('loss_lm_recorder', 'loss_lm', False),
        ]

        self.Recorders = []
        for attr_name, rec_name, log_first in recorder_configs:
            recorder = Recorder(rec_name, self.log, log_first)
            setattr(self, attr_name, recorder)
            self.Recorders.append(recorder)

        # Save hyperparameters
        self.save_hyperparameters(ignore=['model'])

        self.validation_step_outputs = []

    def forward(self, batch):
        """Run forward pass through the underlying model."""
        return self.model(
            batch['spectrum'],
            batch['precursor'],
            batch['spectrum_mask'],
            batch['peptide_token'],
            batch['peptide_mask']
        )

# --------------------------- train ---------------------------

    def training_step(self, batch, batch_idx):
        # Compute representations with the online model
        outputs = self(batch)
        # Compute language modeling loss
        _, loss_lm = self.model.compute_lm_logits(
            outputs["spectrum_embeds"],
            outputs["spectrum_embeds_mask"],
            outputs["peptide_token"],
            outputs["peptide_mask"],
            outputs["precursor_emds"],
        )

        # Record training metrics
        self.lr_recorder(self._get_current_lr())
        self.loss_lm_recorder(loss_lm.item())

        return loss_lm
    
# --------------------------- val ---------------------------

    def validation_step(self, batch, batch_idx):  
        # Compute representations with the online model
        outputs = self(batch)
        logits, loss_lm = self.model.compute_lm_logits(
            outputs["spectrum_embeds"],
            outputs["spectrum_embeds_mask"],
            outputs["peptide_token"],
            outputs["peptide_mask"],
            outputs["precursor_emds"],
        )
        pred_token_ids = logits.argmax(dim=-1)  # [B, seq_len]

        # Compute token-level and sequence-level de novo metrics
        denovo_metrics = self._calc_denovo_token_metrics(
            pred_token_ids=pred_token_ids,
            true_token_ids=batch['peptide_token'],
            pad_token=0, 
            dec_token=AA_TO_IDX["[DEC]"],
            eos_token=AA_TO_IDX["[EOS]"]
        )
        self.validation_step_outputs.append({
            "loss_lm": loss_lm,
            "denovo_exact_acc": denovo_metrics["exact_acc"],
            "denovo_token_acc": denovo_metrics["token_acc"],
        })
    
    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            return
        metric_names = self.validation_step_outputs[0].keys()
        local_avg = {}
        for metric_name in metric_names:
            local_avg[metric_name] = torch.stack(
                [step_output[metric_name] for step_output in self.validation_step_outputs]
            ).mean()

        self.validation_step_outputs.clear()

        for metric_name in metric_names:
            prog_bar = (metric_name == "loss_psa")
            self.log(f"val/{metric_name}", local_avg[metric_name], sync_dist=True, prog_bar=prog_bar)

# --------------------------- General Settings ---------------------------

    def configure_optimizers(self):
        param_groups = [
            {"params": self.parameters(), "lr": self.lr, "weight_decay": self.weight_decay},
        ]
        optimizer = torch.optim.AdamW(param_groups)
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=self._get_lr_scale),
            "interval": "step",
            "frequency": 1
        }

        return [optimizer], [scheduler]

    def _get_lr_scale(self, step):
        """Linear warmup followed by cosine decay learning-rate schedule."""
        if step < self.warmup_step:
            return float(step) / float(max(1, self.warmup_step))
        remaining_steps = self.trainer.max_steps - self.warmup_step
        progress = float(step - self.warmup_step) / float(max(1, remaining_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _get_current_lr(self):
        """Return the current optimizer learning rate."""
        return self.trainer.optimizers[0].param_groups[0]['lr']

    def _calc_denovo_token_metrics(self, pred_token_ids, true_token_ids, pad_token, dec_token, eos_token):
        """
        Compute de novo sequencing metrics directly from token IDs.

        Returns:
            dict: ``exact_acc`` (fraction of exact full-sequence matches) and
            ``token_acc`` (per-token accuracy over valid amino acid positions).
        """
        # Identify valid token positions and lengths in ground-truth sequences
        true_mask = (true_token_ids != pad_token) & (true_token_ids != dec_token) & (true_token_ids != eos_token)
        true_lengths = true_mask.sum(dim=1)

        # Align predicted and ground-truth sequence lengths
        min_length = min(pred_token_ids.size(1), true_token_ids.size(1))
        pred_truncated = pred_token_ids[:, :min_length]
        true_truncated = true_token_ids[:, :min_length]
        mask_truncated = true_mask[:, :min_length]
        length_mask = torch.arange(min_length, device=self.device).unsqueeze(0) < true_lengths.unsqueeze(1)  # [B, min_len]
        valid_mask = mask_truncated & length_mask  # [B, min_len]
        # Compute exact sequence-level match accuracy
        valid_counts = valid_mask.sum(dim=1)
        match_counts = (pred_truncated == true_truncated) & valid_mask
        match_counts = match_counts.sum(dim=1)

        exact_match = (match_counts == valid_counts) & (valid_counts > 0)
        exact_acc = exact_match.float().mean()

        # Compute token-level accuracy

        total_valid = valid_mask.sum()
        token_acc = (match_counts.sum().float() / total_valid) if total_valid > 0 else torch.tensor(0.0, device=self.device)
                
        return {
            "exact_acc": exact_acc,
            "token_acc": token_acc
        }    
    