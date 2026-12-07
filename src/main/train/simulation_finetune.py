"""Fine-tuning script for the UltraProt fragment-intensity prediction model (Configuration II)."""
from pathlib import Path

import torch
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from src.utils.ckpt_loader import CheckpointLoader
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from src.train.simulation_finetune import SimulationTrainModule
from src.models.ultraprot import UltraProt
from src.models.ultraprot_simu import UltraProtSimu
from src.datasets.datamodule import SimulationTheoreticalDataModule

torch.set_float32_matmul_precision('medium')


def _is_ultraprot_simu_checkpoint(checkpoint_path: str) -> bool:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    for key in state_dict.keys():
        if key.startswith("model."):
            key = key[len("model."):]
        if key.startswith("output_head.") or key.startswith("precursor_mz_encoder.") \
            or key.startswith("charge_encoder.") or key.startswith("act_type_encoder."):
            return True
    return False


@hydra.main(version_base='1.3', config_path='../../configs', config_name='config')
def main(cfg: DictConfig):
    """
    Main fine-tuning function for spectrum simulation model.
    
    Args:
        cfg: Hydra configuration object containing model, training, and dataset settings
    """
    model = None
    resume_path = getattr(cfg.general, "resume", None)
    if resume_path:
        if _is_ultraprot_simu_checkpoint(resume_path):
            model = UltraProtSimu(
                base_model=None,
                hidden_size=cfg.model.med_config.hidden_size,
                min_mz=cfg.datasets.min_mz,
                max_mz=cfg.datasets.max_mz,
                bin_size=cfg.datasets.get("bin_size", 0.1),
                max_len=cfg.datasets.get("max_len", 50),
                max_by_charge=cfg.datasets.get("max_by_charge", 3),
                neutral_loss_types=cfg.datasets.get("neutral_loss_types", None),
                med_config=cfg.model.get("med_config"),
            )
            model = CheckpointLoader.load_model_only(resume_path, model)
        else:
            base_model = UltraProt(**cfg.model)
            base_model = CheckpointLoader.load_model_only(resume_path, base_model)
            simu_kwargs = OmegaConf.to_container(cfg.model, resolve=True)
            simu_kwargs["hidden_size"] = cfg.model.med_config.hidden_size
            simu_kwargs["max_by_charge"] = cfg.datasets.get("max_by_charge", simu_kwargs.get("max_by_charge", 3))
            model = UltraProtSimu(
                base_model=base_model,
                min_mz=cfg.datasets.min_mz,
                max_mz=cfg.datasets.max_mz,
                bin_size=cfg.datasets.get("bin_size", 0.1),
                max_len=cfg.datasets.get("max_len", 50),
                neutral_loss_types=cfg.datasets.get("neutral_loss_types", None),
                **simu_kwargs,
            )
    else:
        base_model = UltraProt(**cfg.model)
        simu_kwargs = OmegaConf.to_container(cfg.model, resolve=True)
        simu_kwargs["hidden_size"] = cfg.model.med_config.hidden_size
        simu_kwargs["max_by_charge"] = cfg.datasets.get("max_by_charge", simu_kwargs.get("max_by_charge", 3))
        model = UltraProtSimu(
            base_model=base_model,
            min_mz=cfg.datasets.min_mz,
            max_mz=cfg.datasets.max_mz,
            bin_size=cfg.datasets.get("bin_size", 0.1),
            max_len=cfg.datasets.get("max_len", 50),
            neutral_loss_types=cfg.datasets.get("neutral_loss_types", None),
            **simu_kwargs,
        )
    # Create DataModule
    dataModule = SimulationTheoreticalDataModule(
        cfg.datasets,
        num_workers=cfg.train.num_workers,
        pin_memory=getattr(cfg.train, "pin_memory", True)
    )
    
    # Create Lightning training module
    train_cfg = cfg.train
    trainModule = SimulationTrainModule(
        model=model,
        **train_cfg,
    )
    
    # Configure loggers and callbacks
    name = f"{cfg.datasets.name}_lr{train_cfg.learning_rate}_bs{cfg.datasets.train_batch_size}"
    log_dir = Path(HydraConfig.get().runtime.output_dir) / "logs"
    loggers = [
        CSVLogger(save_dir=str(log_dir), name=name),
    ]
    
    call_back = []
    call_back.append(ModelCheckpoint(
        filename="epoch_{epoch:03d}_loss_{val/loss:.4f}",
        every_n_epochs=1,
        save_top_k=-1, 
        save_weights_only=False,  
        verbose=True,
    ))
    
    # Create PyTorch Lightning Trainer
    use_gpu = torch.cuda.is_available()
    trainer = Trainer(
        max_steps=cfg.datasets.get('steps', None),
        max_epochs=cfg.datasets.get('n_epochs', None),
        val_check_interval=cfg.general.val_check_interval if cfg.general.val_check_interval is not None else None,
        check_val_every_n_epoch=cfg.general.check_val_every_n_epoch if cfg.general.check_val_every_n_epoch is not None else None,
        precision="bf16-mixed",
        strategy="ddp_find_unused_parameters_true",
        accelerator="gpu" if use_gpu else "cpu",
        devices=cfg.general.gpus if use_gpu else 1,
        log_every_n_steps=10,
        logger=loggers,
        accumulate_grad_batches=train_cfg.gradient_accumulation_steps,
        callbacks=call_back,
        gradient_clip_val=train_cfg.gradient_clip_val,
        gradient_clip_algorithm=train_cfg.gradient_clip_algorithm,
    )
    
    trainer.fit(trainModule, datamodule=dataModule)


if __name__ == "__main__":
    main()

