"""
Fine-tuning script for UltraProt model using LoRA (Low-Rank Adaptation).
This script sets up the model, applies LoRA adapters, and trains the model
using PyTorch Lightning with various callbacks and optimizations.
"""
import sys
import os
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import torch
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from src.utils.ckpt_loader import CheckpointLoader
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from src.datasets.datamodule import PretrainDataModule
from src.train.denovo_finetune import DenovoTrainModule
from src.models.ultraprot import UltraProt, UltraProtPeftModel
from src.utils.callback import EMACallback as EMA
from peft import LoraConfig
torch.set_float32_matmul_precision('medium')


@hydra.main(version_base='1.3', config_path='../../configs', config_name='config')
def main(cfg: DictConfig):
    """
    Main fine-tuning function that sets up the model, data, and trainer.
    
    Args:
        cfg: Hydra configuration object containing model, training, and dataset settings
    """
    # Initialize the base model
    model = UltraProt(** cfg.model)
    model=CheckpointLoader.load_model_only( cfg.general.resume, model)
    lora_config = LoraConfig(
        r=8,              
        lora_alpha=32,       
        target_modules=[
            "query",          
            "value",          
        ],
        lora_dropout=0.05,    
        bias="none",          
        task_type="FEATURE_EXTRACTION", 
    )
    model = UltraProtPeftModel(model, lora_config)

    print(f"Trainable parameter: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataModule = PretrainDataModule(
        cfg.datasets, 
        num_workers=cfg.train.num_workers, 
        pin_memory=getattr(cfg.train, "pin_memory", True)
    )
    trainModule = DenovoTrainModule(model, **cfg.train)
               
    name = f"{cfg.datasets.name}_lr{cfg.train.learning_rate}_bs{cfg.datasets.train_batch_size}"
    log_dir = Path(HydraConfig.get().runtime.output_dir) / "logs"
    loggers = [
        CSVLogger(save_dir=str(log_dir), name=name),
    ]
    call_back = []
    call_back.append(EMA(
        decay=cfg.train.ema_decay if hasattr(cfg.train, 'ema_decay') else 0.999,
    )) 
    call_back.append(EarlyStopping(
        monitor="val/loss_lm",  
        mode="min", 
        patience=cfg.general.early_stop_patience, 
        verbose=True,
        check_finite=True 
    ))
    call_back.append(ModelCheckpoint(
        filename="epoch_{epoch:03d}_denovo_loss_{val/loss_lm:.4f}",
        every_n_epochs=1,  
        save_top_k=-1, 
        save_weights_only=False,  
        verbose=True 
    ))

    use_gpu = torch.cuda.is_available()
    trainer = Trainer(
        max_steps=cfg.datasets.get("steps", -1),
        max_epochs=cfg.datasets.get("n_epochs", None),
        precision="bf16-mixed",
        strategy="ddp_find_unused_parameters_true",
        accelerator="gpu" if use_gpu else "cpu",
        devices=cfg.general.gpus if use_gpu else 1,
        check_val_every_n_epoch=cfg.general.get("check_val_every_n_epoch", 1),
        log_every_n_steps=10,
        logger=loggers,
        accumulate_grad_batches=cfg.train.gradient_accumulation_steps,
        callbacks=call_back,
        gradient_clip_val=cfg.train.gradient_clip_val,
        gradient_clip_algorithm=cfg.train.gradient_clip_algorithm,
    )

    trainer.fit(trainModule, datamodule=dataModule)

if __name__ == "__main__":

    main()

