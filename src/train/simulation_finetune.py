import math
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from src.utils.recorder import Recorder
from src.utils.losses import masked_spectral_cosine, spectral_contrast_loss


class SimulationTrainModule(pl.LightningModule):
    def __init__(
        self,
        model,
        learning_rate=3e-4, 
        weight_decay=0.01,
        warmup_step=1000,
        lr_scale=10,
        ohem_ratio=0.1,  # OHEM ratio retaining the top 10% hardest samples
        **kwargs
    ):
        super().__init__()
        self.model = model
        
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.warmup_step = warmup_step
        self.lr_scale = lr_scale
        self.ohem_ratio = ohem_ratio
        
        recorder_configs = [
            ('lr_recorder', 'lr', False),
            ('loss_recorder', 'loss', True),
        ]
        
        self.Recorders = []
        for attr_name, rec_name, log_first in recorder_configs:
            recorder = Recorder(rec_name, self.log, log_first)
            setattr(self, attr_name, recorder)
            self.Recorders.append(recorder)
        
        self.save_hyperparameters(ignore=['model'])

        self._validation_totals = None
    
    def forward(self, batch):
        return self.model(
            peptide_token=batch['peptide_token'],
            peptide_mask=batch['peptide_mask'],
            precursor=batch['precursor'],
            act_type=batch['act_type'],
            nce=batch['nce'],
        )
    
    
    def training_step(self, batch, batch_idx):
        outputs = self(batch)
        
        loss = spectral_contrast_loss(
            outputs['intensity_predictions'],
            batch['intensity_labels'],
            batch['valid_ion_mask'],
            distributed=True,
        )

        self.lr_recorder(self._get_current_lr())
        self.loss_recorder(loss.item())

        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Log metrics at specified intervals."""
        log_every_n_steps = getattr(self.trainer, 'log_every_n_steps', 10)
        if log_every_n_steps > 0 and self.trainer.global_step % log_every_n_steps == 0:
            for recorder in self.Recorders:
                recorder.log_metrics()
    
    
    def on_validation_epoch_start(self):
        self._validation_totals = torch.zeros(4, dtype=torch.float64, device=self.device)

    def validation_step(self, batch, batch_idx):
        pred = self(batch)['intensity_predictions'].float()
        target = batch['intensity_labels'].float()
        mask = batch['valid_ion_mask']
        cosine, usable = masked_spectral_cosine(pred, target, mask)
        eligible = mask & usable[:, None]
        # Cosine is averaged over spectra and absolute error over eligible ions.
        self._validation_totals += torch.stack([
            (1.0 - cosine[usable]).sum(),
            usable.sum(),
            (pred - target).abs().masked_fill(~eligible, 0).sum(),
            eligible.sum(),
        ]).detach()

    def on_validation_epoch_end(self):
        totals = self._validation_totals
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(totals)
        if totals[1].item() == 0:
            raise ValueError("No spectra with nonzero masked targets in validation")
        cos_loss = totals[0] / totals[1]
        self.log('val/loss', cos_loss, prog_bar=True)
        self.log('val/cos_loss', cos_loss, prog_bar=True)
        self.log('val/l1_loss', totals[2] / totals[3], prog_bar=True)

    def configure_optimizers(self):
        # Separate base_encoder and task-head parameters by weight-decay eligibility
        base_model_params_wd = []  # base_encoder parameters with weight decay
        base_model_params_no_wd = []  # base_encoder parameters without weight decay
        new_params_wd = []  # Task-head parameters with weight decay
        new_params_no_wd = []  # Task-head parameters without weight decay

        def should_decay(name):
            """Return True if weight decay should be applied to the named parameter."""
            # Exclude bias parameters from weight decay
            if 'bias' in name.lower():
                return False
            # Exclude normalization parameters from weight decay
            if 'layernorm' in name.lower() or 'layer_norm' in name.lower() or 'norm' in name.lower():
                return False
            return True
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'base_encoder' in name:
                    if should_decay(name):
                        base_model_params_wd.append(param)
                    else:
                        base_model_params_no_wd.append(param)
                else:
                    if should_decay(name):
                        new_params_wd.append(param)
                    else:
                        new_params_no_wd.append(param)

        # Build parameter groups with distinct learning rates and weight decay
        param_groups = []

        # Base encoder parameter groups
        if base_model_params_wd:
            param_groups.append({
                "params": base_model_params_wd,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
            })
        if base_model_params_no_wd:
            param_groups.append({
                "params": base_model_params_no_wd,
                "lr": self.lr,
                "weight_decay": 0.0,
            })

        # Task-head parameter groups
        if new_params_wd:
            param_groups.append({
                "params": new_params_wd,
                "lr": self.lr * self.lr_scale,
                "weight_decay": self.weight_decay,
            })
        if new_params_no_wd:
            param_groups.append({
                "params": new_params_no_wd,
                "lr": self.lr * self.lr_scale,
                "weight_decay": 0.0,
            })

        # Log trainable parameter counts
        if base_model_params_wd or base_model_params_no_wd:
            base_model_num = sum(p.numel() for p in base_model_params_wd + base_model_params_no_wd)
            base_model_wd_num = sum(p.numel() for p in base_model_params_wd)
            base_model_no_wd_num = sum(p.numel() for p in base_model_params_no_wd)
            print(f"Base encoder trainable parameters: {base_model_num:,} (with wd: {base_model_wd_num:,}, no wd: {base_model_no_wd_num:,})")
        if new_params_wd or new_params_no_wd:
            new_params_num = sum(p.numel() for p in new_params_wd + new_params_no_wd)
            new_params_wd_num = sum(p.numel() for p in new_params_wd)
            new_params_no_wd_num = sum(p.numel() for p in new_params_no_wd)
            print(f"New parameters: {new_params_num:,} (with wd: {new_params_wd_num:,}, no wd: {new_params_no_wd_num:,})")
        
        optimizer = torch.optim.AdamW(param_groups)
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=self._get_lr_scale),
            "interval": "step",
            "frequency": 1
        }
        
        return [optimizer], [scheduler]
    
    
    def _get_lr_scale(self, step):
        if step < self.warmup_step:
            return float(step) / float(max(1, self.warmup_step))
        remaining_steps = self.trainer.max_steps - self.warmup_step
        progress = float(step - self.warmup_step) / float(max(1, remaining_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    
    def _get_current_lr(self):
        return self.trainer.optimizers[0].param_groups[0]['lr']
