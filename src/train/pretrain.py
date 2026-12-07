import math
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.constants import AA_TO_IDX, NL_TO_IDX
from src.utils.callback import EMACallback as EMA
from src.utils.recorder import Recorder

class PretrainModule(pl.LightningModule):
    def __init__(self, model, queue_size=57600 * 8, learning_rate=1e-5, lr_scale = 10, learnable_temp = False,
                 weight_decay=0.01, temp_init=0.07, temp_min=0.01, temp_max=0.5, warmup_step=1000, max_len = 50, **kwargs):
        super().__init__()
        self.model = model
        pl.LightningModule.on_train_batch_start
        # optimizer
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.queue_size = queue_size
        self.warmup_step = warmup_step
        self.lr_scale = lr_scale

        # Contrastive temperature
        self.use_learnable_temp = learnable_temp
        self.temp_min = temp_min
        self.temp_max = temp_max
        if self.use_learnable_temp:
            self.temp = nn.Parameter(torch.tensor(temp_init, device=self.device))
        else:
            self.temp = torch.tensor(temp_init, device=self.device, requires_grad=False)
        # Momentum memory queue
        self.register_buffer("spectrum_queue", torch.randn(model.embed_dim, queue_size))
        self.register_buffer("pep_queue", torch.randn(model.embed_dim, queue_size))
        self.register_buffer("peptide_token_queue", torch.zeros(queue_size, max_len, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.spectrum_queue = F.normalize(self.spectrum_queue, dim=0)
        self.pep_queue = F.normalize(self.pep_queue, dim=0)

        # Auxiliary task heads
        hidden_size = self.model.pep_encoder.config.hidden_size
        self.ion_type_head  = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        self.neutral_loss_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, len(NL_TO_IDX))
        )

        # Metric recorders
        recorder_configs = [
            ('loss_recorder', 'loss', True),
            ('lr_recorder', 'lr', True),
            ('loss_psa_recorder', 'loss_psa', False),
            ('loss_lm_recorder', 'loss_lm', False),
            ('loss_nl_recorder', 'loss_nl', False),
            ('loss_il_recorder', 'loss_il', False),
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

    def on_fit_start(self):
        for callback in self.trainer.callbacks:
            if isinstance(callback, EMA):
                self.ema_callback = callback
                return

# --------------------------- train ---------------------------

    def on_train_batch_start(self, batch, batch_idx, unused=0): 
        with torch.no_grad():
            ema_outputs = self.ema_callback.ema_model(
                batch['spectrum'],
                batch['precursor'],
                batch['spectrum_mask'],
                batch['peptide_token'],
                batch['peptide_mask']
            )
            spec_feat_k = ema_outputs['spectrum_feat']  # [B, embed_dim]
            pep_feat_k = ema_outputs['pep_feat']        # [B, embed_dim]
            peptide_tokens = batch['peptide_token']     # [B, seq_len]
            
            self.gathered_spec_k = self.all_gather(spec_feat_k).view(-1, spec_feat_k.shape[-1])  # [global_B, embed_dim]
            self.gathered_pep_k = self.all_gather(pep_feat_k).view(-1, pep_feat_k.shape[-1])    # [global_B, embed_dim]
            self.gathered_peptoken_k = self.all_gather(peptide_tokens).view(-1, peptide_tokens.shape[-1])  # [global_B, seq_len]
            
            self._dequeue_and_enqueue(self.gathered_spec_k, self.gathered_pep_k, self.gathered_peptoken_k)

            self.temp.clamp_(self.temp_min, self.temp_max)  

    def training_step(self, batch, batch_idx):
        # Compute representations with the online model
        outputs = self(batch)

        # Compute multi-task training losses
        _, loss_lm = self.model.compute_lm_logits(
            outputs["spectrum_embeds"],
            outputs["spectrum_embeds_mask"],
            outputs["peptide_token"],
            outputs["peptide_mask"],
            outputs["precursor_emds"],
        )
        loss_psa = self._compute_psa_loss(outputs)
        loss_il, loss_nl = self._compute_proxy_loss(outputs, batch['ion_types'], batch['neutral_loss'])
        total_loss = loss_lm * 2 + loss_psa + (loss_il + loss_nl) * 0.1

        # Record training metrics
        self.loss_recorder(total_loss.item())
        self.lr_recorder(self._get_current_lr())
        self.loss_psa_recorder(loss_psa.item())
        self.loss_lm_recorder(loss_lm.item())
        self.loss_il_recorder(loss_il.item())
        self.loss_nl_recorder(loss_nl.item())

        return total_loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Log metrics at specified intervals."""
        log_every_n_steps = getattr(self.trainer, 'log_every_n_steps', 10)
        if log_every_n_steps > 0 and self.trainer.global_step % log_every_n_steps == 0:
            for recorder in self.Recorders:
                recorder.log_metrics()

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

        # Contrastive learning metrics
        q_spectrum = outputs['spectrum_feat']  # [B, D]
        q_pep = outputs['pep_feat']            # [B, D]
        current_pep_tokens = batch['peptide_token']  # [B, seq_len]
        B = q_spectrum.size(0) 
        
        pep_feat_all = torch.cat([q_pep, self.pep_queue.T], dim=0)  # [B + Q, D]
        spectrum_feat_all = torch.cat([q_spectrum, self.spectrum_queue.T], dim=0)  # [B + Q, D]
        
        batch_pos_mask = (current_pep_tokens.unsqueeze(1) == current_pep_tokens.unsqueeze(0)).all(dim=2).float()  # [B, B]
        queue_pos_mask = (current_pep_tokens.unsqueeze(1) == self.peptide_token_queue.unsqueeze(0)).all(dim=2).float()  # [B, Q]
        pos_mask = torch.cat([batch_pos_mask, queue_pos_mask], dim=1)  # [B, B+Q]

        sim_s2p = q_spectrum @ pep_feat_all.T / self.temp  # [B, B+Q]
        sim_p2s = q_pep @ spectrum_feat_all.T / self.temp  # [B, B+Q]
        
        exp_sim_s2p = torch.exp(sim_s2p)
        exp_sim_p2s = torch.exp(sim_p2s)
        loss_s2p = -torch.log((exp_sim_s2p * pos_mask).sum(dim=1) / exp_sim_s2p.sum(dim=1)).mean()
        loss_p2s = -torch.log((exp_sim_p2s * pos_mask).sum(dim=1) / exp_sim_p2s.sum(dim=1)).mean()
        loss_psa = (loss_s2p + loss_p2s) / 2
        
        pred_idx_s2p = sim_s2p.argmax(dim=1)  
        acc_s2p = pos_mask[torch.arange(B, device=self.device), pred_idx_s2p].mean() 
        
        pred_idx_p2s = sim_p2s.argmax(dim=1) 
        acc_p2s = pos_mask[torch.arange(B, device=self.device), pred_idx_p2s].mean()
        
        if 'ion_types' in batch and 'neutral_loss' in batch:
            loss_il, loss_nl = self._compute_proxy_loss(
                outputs,
                batch['ion_types'],
                batch['neutral_loss'],
            )
        else:
            loss_il = torch.tensor(0.0, device=self.device)
            loss_nl = torch.tensor(0.0, device=self.device)
        
        self.validation_step_outputs.append({
            # De novo
            "loss_lm": loss_lm,
            "denovo_exact_acc": denovo_metrics["exact_acc"],
            "denovo_token_acc": denovo_metrics["token_acc"],

            # PSA contrastive learning
            "loss_psa": loss_psa,
            "acc_s2p": acc_s2p,
            "acc_p2s": acc_p2s,

            # Auxiliary tasks
            "loss_il": loss_il,
            "loss_nl": loss_nl,

            # Total multi-task loss
            "loss": loss_lm * 2 + loss_psa + (loss_il + loss_nl) * 0.1,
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
            prog_bar = (metric_name == "denovo_token_acc")
            self.log(f"val/{metric_name}", local_avg[metric_name], sync_dist=True, prog_bar=prog_bar)
        
# --------------------------- loss ---------------------------

    def _compute_psa_loss(self, outputs):
        q_spectrum = outputs['spectrum_feat']  # [B, D]
        q_pep = outputs['pep_feat']            # [B, D]
        peptide_token = outputs['peptide_token']
        
        queue_peptide_tokens = self.peptide_token_queue
        
        pos_mask = (peptide_token.unsqueeze(1) == queue_peptide_tokens.unsqueeze(0)).all(dim=2).float()
        
        sim_s2p = q_spectrum @ self.pep_queue / self.temp  # [B, Q]
        sim_p2s = q_pep @ self.spectrum_queue / self.temp  # [B, Q]
        
        exp_sim_s2p = torch.exp(sim_s2p)
        exp_sim_p2s = torch.exp(sim_p2s)
        
        loss_s2p = -torch.log((exp_sim_s2p * pos_mask).sum(dim=1) / exp_sim_s2p.sum(dim=1)).mean()
        loss_p2s = -torch.log((exp_sim_p2s * pos_mask).sum(dim=1) / exp_sim_p2s.sum(dim=1)).mean()
        
        return (loss_s2p + loss_p2s) / 2

    def _compute_proxy_loss(self, outputs, ion_type_label, neutral_loss_labels):
        peak_embeds = outputs['spectrum_embeds'][:, 1:, :]  
        peak_embeds_mask = outputs['spectrum_embeds_mask'][:, 1:] 

        # ion type
        ion_preds = self.ion_type_head(peak_embeds).squeeze(-1)
        valid_mask = peak_embeds_mask.float()
        ion_loss = F.mse_loss(ion_preds * valid_mask, ion_type_label * valid_mask, reduction='sum')
        valid_num = valid_mask.sum()
        peptide_length = outputs['peptide_token'].shape[1]
        ion_loss = ion_loss / (valid_num * peptide_length) if valid_num > 0 else torch.tensor(0.0, device=self.device)

        # neutral loss
        neutral_logits = self.neutral_loss_head(peak_embeds)
        neutral_loss = F.cross_entropy(
        neutral_logits.view(-1, neutral_logits.size(-1)),
        neutral_loss_labels.view(-1),
        ignore_index=-100,
        )

        return ion_loss, neutral_loss

# --------------------------- General Settings ---------------------------

    @torch.no_grad()
    def _dequeue_and_enqueue(self, spec_feat, pep_feat, peptide_token):
        """Update the FIFO momentum memory queues."""
        batch_size = spec_feat.shape[0]
        ptr = int(self.queue_ptr)

        indices = (torch.arange(batch_size, device=self.device) + ptr) % self.queue_size

        # Update queues
        self.spectrum_queue[:, indices] = spec_feat.T
        self.pep_queue[:, indices] = pep_feat.T
        self.peptide_token_queue[indices] = peptide_token

        # Advance queue pointer
        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr
    
    def configure_optimizers(self):
        shared_params = self.model.parameters()
        task_head_params = (
            list(self.ion_type_head.parameters()) + 
            list(self.neutral_loss_head.parameters()) 
        )
        param_groups = [
            {"params": shared_params, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": task_head_params, "lr": self.lr * self.lr_scale, "weight_decay": self.weight_decay},
        ]
        if self.use_learnable_temp:
            param_groups.append({"params": self.temp, "lr": self.lr, "weight_decay": 0.0})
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

# --------------------------- metrics ---------------------------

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