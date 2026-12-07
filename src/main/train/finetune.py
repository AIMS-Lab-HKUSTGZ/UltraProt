"""Main fine-tuning script for UltraProt."""
from pathlib import Path
import torch
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from src.datasets.datamodule import PretrainDataModule
from src.train.pretrain import PretrainModule
from src.models.ultraprot import UltraProt
from src.utils.callback import EMACallback as EMA
from src.utils.ckpt_loader import CheckpointLoader
torch.set_float32_matmul_precision('medium')

@hydra.main(version_base='1.3', config_path='../../configs', config_name='config')
def main(cfg: DictConfig):
    model = UltraProt(**cfg.model)
    model = CheckpointLoader.load_model_only( cfg.general.resume,model)
    dataModule = PretrainDataModule(cfg.datasets, num_workers=cfg.train.num_workers, pin_memory=getattr(cfg.train, "pin_memory", True))
    trainModule = PretrainModule(model, max_len= cfg.datasets.max_len, **cfg.train)
               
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
        monitor="val/loss",  
        mode="min", 
        patience=cfg.general.early_stop_patience, 
        verbose=True,
        check_finite=True 
    ))
    call_back.append(ModelCheckpoint(
        filename="epoch_{epoch:03d}_denovo_loss_{val/loss:.4f}",
        every_n_epochs=1,  
        save_top_k=-1, 
        save_weights_only=False,  
        verbose=True 
    ))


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

