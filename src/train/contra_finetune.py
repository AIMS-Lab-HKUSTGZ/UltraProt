import math
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.callback import EMACallback as EMA
from src.utils.recorder import Recorder

class TestTrainModule(pl.LightningModule):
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

        # Metric recorders
        recorder_configs = [
            ('lr_recorder', 'lr', True),
            ('loss_psa_recorder', 'loss_psa', False),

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
        # Compute PSA contrastive loss
        loss_psa = self._compute_psa_loss(outputs)

        # Record training metrics
        self.lr_recorder(self._get_current_lr())
        self.loss_psa_recorder(loss_psa.item())

        return loss_psa
    
# --------------------------- val ---------------------------

    def validation_step(self, batch, batch_idx):  
        # Compute representations with the online model
        outputs = self(batch)
        # Contrastive learning metrics
        q_spectrum = outputs['spectrum_feat']
        q_pep = outputs['pep_feat']

        # Compute cross-modal similarity matrices
        pep_feat_all = torch.cat([q_pep.t(), self.pep_queue], dim=1)
        spectrum_feat_all = torch.cat([q_spectrum.t(), self.spectrum_queue], dim=1)
        sim_s2p = q_spectrum @ pep_feat_all / self.temp
        sim_p2s = q_pep @ spectrum_feat_all / self.temp

        # Compute PSA contrastive loss and retrieval accuracies
        labels = torch.arange(q_spectrum.size(0), device=self.device)
        loss_psa = (F.cross_entropy(sim_s2p, labels) + F.cross_entropy(sim_p2s, labels)) / 2
        acc_s2p = (sim_s2p.argmax(dim=1) == labels).float().mean()
        acc_p2s = (sim_p2s.argmax(dim=1) == labels).float().mean()

        self.validation_step_outputs.append({
            # PSA contrastive learning
            "loss_psa": loss_psa,
            "acc_s2p": acc_s2p,
            "acc_p2s": acc_p2s,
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
        param_groups = [
            {"params": self.parameters(), "lr": self.lr, "weight_decay": self.weight_decay},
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
    