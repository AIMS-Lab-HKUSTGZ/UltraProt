"""Training module for peptide retention time (RT) and CCS prediction."""
import math
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from src.utils.recorder import Recorder


class PropertyTrainModule(pl.LightningModule):
    def __init__(
        self,
        model,
        task='rt',  # 'rt' or 'ccs'
        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_step=1000,
        lr_scale=10,
        **kwargs
    ):
        super().__init__()
        self.model = model
        self.task = task
        assert self.task in ['rt', 'ccs']
        
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.warmup_step = warmup_step
        self.lr_scale = lr_scale
        
        # Metric recorders

        recorder_configs = [
            ('loss_recorder', 'loss', True),
            ('lr_recorder', 'lr', True),
        ]

        self.Recorders = []
        for attr_name, rec_name, log_first in recorder_configs:
            recorder = Recorder(rec_name, self.log, log_first)
            setattr(self, attr_name, recorder)
            self.Recorders.append(recorder)

        self.save_hyperparameters(ignore=['model'])
        self.validation_step_outputs = []
    
    def forward(self, batch):
        kwargs = {
            'peptide_token': batch['peptide_token'],
            'peptide_mask': batch['peptide_mask'],
        }
        # Pass precursor charge for the CCS prediction task
        if self.task == 'ccs':
            kwargs['charge'] = batch['charge']
        return self.model(**kwargs)
    
    def training_step(self, batch, batch_idx):
        outputs = self(batch)
        property_pred = outputs['property_pred']

        # Use normalized target values (must be finite; raw RT/CCS columns are not copied here)
        if self.task == 'rt':
            target = batch['irt_normalized']
        else:  # ccs
            target = batch['ccs_normalized']
        if not torch.isfinite(target).all():
            col = 'irt_scaled' if self.task == 'rt' else 'ccs_scaled'
            raise ValueError(
                f"Non-finite training target encountered for task='{self.task}'. "
                f"Ensure the training CSV contains finite standardized '{col}' values."
            )

        loss = F.mse_loss(property_pred, target)
        
        self.lr_recorder(self._get_current_lr())
        self.loss_recorder(loss.item())
        
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Log metrics at specified intervals."""
        log_every_n_steps = getattr(self.trainer, 'log_every_n_steps', 10)
        if log_every_n_steps > 0 and self.trainer.global_step % log_every_n_steps == 0:
            for recorder in self.Recorders:
                recorder.log_metrics()
    
    def validation_step(self, batch, batch_idx):
        outputs = self(batch)
        property_pred = outputs['property_pred'].detach().float().view(-1)
        
        # Use normalized target values (must be finite)
        target = (batch['irt_normalized'] if self.task == 'rt' else batch['ccs_normalized']).detach().float().view(-1)
        if not torch.isfinite(target).all():
            col = 'irt_scaled' if self.task == 'rt' else 'ccs_scaled'
            raise ValueError(
                f"Non-finite validation target encountered for task='{self.task}'. "
                f"Ensure the validation CSV contains finite standardized '{col}' values."
            )

        # Accumulate exact global sufficient statistics across batches
        diff = target - property_pred
        self.validation_step_outputs.append({
            'n': torch.tensor(float(target.numel()), device=target.device, dtype=torch.float64),
            'sum_y': target.double().sum(),
            'sum_y2': (target.double() ** 2).sum(),
            'sum_sq_err': (diff.double() ** 2).sum(),
        })
    
    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            return
        
        total_n = torch.stack([o['n'] for o in self.validation_step_outputs]).sum()
        total_y = torch.stack([o['sum_y'] for o in self.validation_step_outputs]).sum()
        total_y2 = torch.stack([o['sum_y2'] for o in self.validation_step_outputs]).sum()
        total_sq_err = torch.stack([o['sum_sq_err'] for o in self.validation_step_outputs]).sum()
        self.validation_step_outputs.clear()

        global_mse = (total_sq_err / total_n.clamp(min=1.0)).float()
        ss_tot = (total_y2 - (total_y ** 2) / total_n.clamp(min=1.0)).clamp(min=0.0)
        global_r2 = (1.0 - total_sq_err / (ss_tot + 1e-8)).float()

        self.log("val/loss", global_mse, sync_dist=True, prog_bar=True)
        self.log("val/r2", global_r2, sync_dist=True, prog_bar=True)
    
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

