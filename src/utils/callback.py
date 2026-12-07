import copy
import torch
import pytorch_lightning as pl

class EMACallback(pl.Callback):
    """Exponential moving average callback for smooth model weight updates."""
    def __init__(self, decay=0.999):
        """Initialize EMA callback."""
        self.decay = decay
        self.ema_model = None
        self.pending_ema_state_dict = None  # Pending EMA state dict to load

    def on_train_start(self, trainer, pl_module):
        """Create EMA model copy at training start."""
        # Create EMA model copy
        self.ema_model = copy.deepcopy(pl_module.model)
        self.ema_model.eval()
        # Load pending EMA state if available
        if self.pending_ema_state_dict is not None:
            self.ema_model.load_state_dict(self.pending_ema_state_dict)
            self.pending_ema_state_dict = None  # Clear pending state
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Update EMA model weights after each training batch."""
        # Update EMA model weights
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), pl_module.model.parameters()):
                ema_param.data.mul_(self.decay).add_(model_param.data, alpha=1 - self.decay)
                
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        # Save EMA weights to checkpoint dictionary
        checkpoint["ema_state_dict"] = self.ema_model.state_dict()

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # Restore EMA weights from checkpoint dictionary
        if "ema_state_dict" in checkpoint:
            self.pending_ema_state_dict = checkpoint["ema_state_dict"]