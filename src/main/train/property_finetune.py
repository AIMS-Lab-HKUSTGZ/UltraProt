"""
Fine-tuning script for UltraProt property prediction model (RT and CCS).
"""
from pathlib import Path
import torch
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from src.utils.ckpt_loader import CheckpointLoader
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from src.train.property_finetune import PropertyTrainModule
from src.models.ultraprot import UltraProt
from src.models.ultraprot_property import UltraProtProperty
from src.datasets.datamodule import PropertyDataModule

torch.set_float32_matmul_precision('medium')


@hydra.main(version_base='1.3', config_path='../../configs', config_name='config')
def main(cfg: DictConfig):
    """
    Main fine-tuning function for RT and CCS prediction model.
    
    Args:
        cfg: Hydra configuration object containing model, training, and dataset settings
    """
    task = cfg.datasets.task  # Defaults to 'rt'; options: 'rt' or 'ccs'
    assert task in ['rt', 'ccs']
    # Load pretrained model if resuming from a checkpoint
    model = None
    if hasattr(cfg.general, 'resume') and cfg.general.resume:
        base_model = UltraProt(**cfg.model)
        base_model = CheckpointLoader.load_model_only(cfg.general.resume, base_model)
        model = UltraProtProperty(base_model=base_model, **cfg.model)
    else:
        model = UltraProtProperty(**cfg.model)
    # Create DataModule
    dataModule = PropertyDataModule(cfg.datasets, task=task, num_workers=cfg.train.num_workers, pin_memory=getattr(cfg.train, "pin_memory", True))
    
    # Create Lightning training module
    train_cfg = cfg.train
    trainModule = PropertyTrainModule(
        model=model,
        task=task,
        **train_cfg,
    )
    
    # Configure loggers and callbacks
    name = f"{cfg.datasets.name}_lr{train_cfg.learning_rate}_bs{cfg.datasets.train_batch_size}_task{task}"
    log_dir = Path(HydraConfig.get().runtime.output_dir) / "logs"
    loggers = [
        CSVLogger(save_dir=str(log_dir), name=name),
    ]
    
    call_back = []
    call_back.append(ModelCheckpoint(
        filename="epoch_{epoch:03d}_loss_{val/loss:.4f}",
        every_n_epochs=1,
        verbose=True,
        monitor='val/loss',
        mode='min',
        save_top_k=5,
        save_last=True,
    ))
    
    # Create PyTorch Lightning Trainer
    use_gpu = torch.cuda.is_available()
    trainer = Trainer(
        max_steps=cfg.datasets.steps,
        precision="bf16-mixed",
        strategy="ddp_find_unused_parameters_true",
        accelerator="gpu" if use_gpu else "cpu",
        devices=cfg.general.gpus if use_gpu else 1,
        val_check_interval=cfg.general.val_check_interval if cfg.general.val_check_interval is not None else None,
        check_val_every_n_epoch=cfg.general.check_val_every_n_epoch if cfg.general.check_val_every_n_epoch is not None else None,
        log_every_n_steps=10,
        logger=loggers,
        accumulate_grad_batches=cfg['train'].gradient_accumulation_steps,
        callbacks=call_back,
        gradient_clip_val=cfg.train.gradient_clip_val,
        gradient_clip_algorithm=cfg.train.gradient_clip_algorithm,
    )
    
    trainer.fit(trainModule, datamodule=dataModule)


if __name__ == "__main__":
    main()

