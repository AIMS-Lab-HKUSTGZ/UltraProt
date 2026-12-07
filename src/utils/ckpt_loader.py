"""Checkpoint utilities for pi-UltraProt (UltraProt).

Supports three checkpoint formats seamlessly:
1. ``ultraprot-weights-v1`` slim inference weights (``model_state_dict``, ``weights_only=True`` safe)
2. PyTorch Lightning training checkpoints (``state_dict`` with ``model.`` prefix)
3. Plain PyTorch ``state_dict`` archives
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningModule
from pytorch_lightning.trainer import Trainer


def _is_unused_encoder_crossattn_key(key: str) -> bool:
    """Match optional encoder cross-attention keys omitted from inference encoders."""
    return (
        key.startswith(("pep_encoder.", "base_encoder."))
        and ".crossattention." in key
    )


def _strip_prefix(state_dict: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    return {
        k[len(prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(prefix)
    }


def _safe_torch_load(checkpoint_path: str) -> Any:
    """Load with ``weights_only=True`` first; fall back only for legacy Lightning .ckpt archives."""
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


class CheckpointLoader:
    """Utility for loading models and training states from checkpoints."""

    @staticmethod
    def extract_model_state_dict(
        checkpoint: Dict[str, Any],
        model_key: str = "model",
    ) -> Dict[str, torch.Tensor]:
        """Extract raw model parameter tensors from any supported UltraProt checkpoint format."""
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")

        if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            state_dict = dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            raw = checkpoint["state_dict"]
            if model_key:
                prefix = f"{model_key}."
                state_dict = _strip_prefix(raw, prefix)
                if not state_dict:
                    raise KeyError(
                        f"No weights starting with '{prefix}' found in checkpoint state_dict."
                    )
            else:
                state_dict = dict(raw)
        else:
            state_dict = dict(checkpoint)

        return state_dict

    @staticmethod
    def load_model_only(
        checkpoint_path: str,
        model: torch.nn.Module,
        model_key: str = "model",
        strict: bool = True,
    ) -> torch.nn.Module:
        """Load model weights strictly while remaining compatible with legacy .ckpt files."""
        checkpoint_path = os.fspath(checkpoint_path)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        checkpoint = _safe_torch_load(checkpoint_path)
        state_dict = CheckpointLoader.extract_model_state_dict(checkpoint, model_key=model_key)

        target_keys = set(model.state_dict().keys())
        state_dict = {
            k: v
            for k, v in state_dict.items()
            if not (_is_unused_encoder_crossattn_key(k) and k not in target_keys)
        }

        model.load_state_dict(state_dict, strict=strict)

        if hasattr(model, "_tie_weights") and callable(model._tie_weights):
            model._tie_weights()

        return model

    @staticmethod
    def load_training_state(
        checkpoint_path: str,
        pl_module: LightningModule,
        trainer: Optional[Trainer] = None,
    ) -> Tuple[LightningModule, Dict[str, Any]]:
        """Load complete PyTorch Lightning training state for resuming training."""
        checkpoint_path = os.fspath(checkpoint_path)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        pl_module.load_state_dict(checkpoint["state_dict"])

        training_state = {
            "epoch": checkpoint.get("epoch", 0),
            "global_step": checkpoint.get("global_step", 0),
            "optimizer_states": checkpoint.get("optimizer_states", []),
            "lr_schedulers": checkpoint.get("lr_schedulers", []),
            "callbacks": checkpoint.get("callbacks", []),
        }

        if trainer:
            if training_state["optimizer_states"] and trainer.optimizers:
                for opt, state in zip(trainer.optimizers, training_state["optimizer_states"]):
                    opt.load_state_dict(state)

            if (
                training_state["lr_schedulers"]
                and hasattr(trainer, "lr_schedulers")
                and trainer.lr_schedulers
            ):
                for sched, state in zip(trainer.lr_schedulers, training_state["lr_schedulers"]):
                    sched.load_state_dict(state)

        return pl_module, training_state

    @staticmethod
    def find_latest_checkpoint(checkpoint_dir: str, pattern: str = "*.ckpt") -> Optional[str]:
        """Find the most recently modified checkpoint file in a directory."""
        if not os.path.exists(checkpoint_dir):
            return None

        ckpt_files = [
            f
            for f in os.listdir(checkpoint_dir)
            if f.endswith((".ckpt", ".pt", ".pth"))
        ]
        if not ckpt_files:
            return None

        ckpt_files.sort(key=lambda f: os.path.getmtime(os.path.join(checkpoint_dir, f)))
        return os.path.join(checkpoint_dir, ckpt_files[-1])

    @staticmethod
    def save_pytorch_model(model: torch.nn.Module, save_path: str) -> None:
        """Save model weights in pure PyTorch state_dict format."""
        torch.save(model.state_dict(), save_path)

    @staticmethod
    def load_config(checkpoint_path: str) -> Optional[DictConfig]:
        """Load saved Hydra configuration from a Lightning checkpoint, if present."""
        checkpoint_path = os.fspath(checkpoint_path)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        checkpoint = _safe_torch_load(checkpoint_path)
        if not isinstance(checkpoint, dict):
            return None

        if "cfg" in checkpoint:
            return checkpoint["cfg"]
        if "hyper_parameters" in checkpoint and isinstance(checkpoint["hyper_parameters"], dict):
            if "cfg" in checkpoint["hyper_parameters"]:
                return checkpoint["hyper_parameters"]["cfg"]
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            if "_cfg" in checkpoint["state_dict"]:
                return checkpoint["state_dict"]["_cfg"]
        return None

    @staticmethod
    def resume_for_testing(
        checkpoint_path: str,
        current_cfg: DictConfig,
        model: torch.nn.Module,
        model_key: str = "model",
    ) -> Tuple[DictConfig, torch.nn.Module]:
        """Load model weights and merge saved config (if any) with current test config."""
        test_params = {
            "test_only": current_cfg.general.get("test_only", None),
            "val_samples_to_generate": current_cfg.general.get("val_samples_to_generate", None),
            "test_samples_to_generate": current_cfg.general.get("test_samples_to_generate", None),
            "gpus": current_cfg.general.get("gpus", None),
            "name": current_cfg.general.get("name", "") + "_resume",
        }
        model = CheckpointLoader.load_model_only(checkpoint_path, model, model_key)

        saved_cfg = CheckpointLoader.load_config(checkpoint_path)
        if saved_cfg is None:
            saved_cfg = current_cfg
        else:
            for key, value in test_params.items():
                if value is not None:
                    if "general" not in saved_cfg:
                        saved_cfg["general"] = {}
                    saved_cfg.general[key] = value
            saved_cfg = OmegaConf.merge(saved_cfg, current_cfg)

        return saved_cfg, model

    @staticmethod
    def resume_for_training(
        checkpoint_path: str,
        current_cfg: DictConfig,
        pl_module: LightningModule,
        trainer: Optional[Trainer] = None,
    ) -> Tuple[DictConfig, LightningModule]:
        """Resume training from a Lightning checkpoint with current config overrides."""
        pl_module, _ = CheckpointLoader.load_training_state(checkpoint_path, pl_module, trainer)
        current_cfg.general.resume = checkpoint_path
        return current_cfg, pl_module
