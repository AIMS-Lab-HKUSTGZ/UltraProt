"""Main de novo peptide sequencing inference script."""
import re
import torch
import os
import json
from collections import defaultdict
from typing import List

from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from src.datasets.datamodule import PretrainDataModule
from src.models.ultraprot import UltraProt  
from src.utils.denovo_metrics import PeptideMetricsCalculator
from src.utils.constants import IDX_TO_AA
from src.utils.ckpt_loader import CheckpointLoader


def _normalize_test_paths(test_paths) -> List[str]:
    if test_paths is None:
        return []
    if isinstance(test_paths, str):
        return [test_paths]
    return list(test_paths)


def _collect_mzml_mgf_files(paths: List[str]) -> List[str]:
    """Recursively collect .mzml and .mgf files (consistent with MGFDataset._collect_files)."""
    out: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            for root, _, files in os.walk(path):
                for f in files:
                    fl = f.lower()
                    if fl.endswith(".mzml") or fl.endswith(".mgf"):
                        out.append(os.path.join(root, f))
        elif os.path.isfile(path):
            pl = path.lower()
            if pl.endswith(".mzml") or pl.endswith(".mgf"):
                out.append(path)
    return sorted(out)


def _per_file_inference_enabled(cfg: DictConfig) -> bool:
    """Return whether per-file mzML/MGF inference is enabled (prefers per_file_inference over legacy mgf_per_file)."""
    g = cfg.general
    v = g.get("per_file_inference", None)
    if v is not None:
        return bool(v)
    return bool(g.get("mgf_per_file", True))


def _safe_result_basename(stem: str) -> str:
    """Sanitize a filename stem by stripping path-unsafe characters and avoiding empty strings."""
    s = re.sub(r'[^\w\-\.\(\)\[\]\+]', '_', stem.strip())
    s = s.strip('._') or 'unnamed'
    return s[:240]


class DenovoInferenceModule(pl.LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.model = UltraProt(** cfg.model)
        
        # Load pretrained weights
        if cfg.general.load_weights is not None:
            CheckpointLoader.load_model_only(cfg.general.load_weights, self.model)
        
        self.metrics_calculator = PeptideMetricsCalculator(
            idx2aa=IDX_TO_AA,
            eos_token="[EOS]",
            pad_token="[PAD]"
        )
        
        # Store predictions for the current process
        self.predictions = []
        self._output_stem_override = None
        
        # Output directory shared across ranks (files are suffixed by rank)
        self.result_dir = cfg.general.get("result_dir", "prediction_results")
        os.makedirs(self.result_dir, exist_ok=True)

        self.save_hyperparameters()

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Default collation makes the Python neutral mass a float64 tensor.
        # MPS cannot transfer doubles, even for metadata unused by the decoder.
        mass = batch.get("neutral_mass")
        if device.type == "mps" and torch.is_tensor(mass) and mass.dtype == torch.float64:
            batch = {**batch, "neutral_mass": mass.float()}
        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def on_test_start(self):
        # Use the same padded attention path as the demo on Apple GPUs.
        # PyTorch 2.8 does not implement the nested-mask check on Metal.
        if self.device.type == "mps":
            self.model.spectrum_encoder.transformer_encoder.use_nested_tensor = False

    def on_test_epoch_start(self):
        """Reset accumulated predictions before each trainer.test run."""
        self.predictions = []

    def forward(self, batch):
        if self.cfg.general.mass_infer:
            return self.model.denovo_infer_with_mass_constraint(
                precursor=batch['precursor'],
                spectrum=batch['spectrum'],
                spectrum_mask=batch['spectrum_mask'],
                max_length=self.cfg.datasets.max_len,
                beams=self.cfg.datasets.get("beams", 40),
            )
        else:
            return self.model.denovo_infer(
                precursor=batch['precursor'],
                spectrum=batch['spectrum'],
                spectrum_mask=batch['spectrum_mask'],
                max_length=self.cfg.datasets.max_len,
                beams=self.cfg.datasets.get("beams", 40),
            )

    def test_step(self, batch, batch_idx):
        topk_results, _ = self(batch)
        batch_size = batch['spectrum'].size(0)
        rank = self.global_rank  # Global rank of the current process
        world_size = self.trainer.world_size if self.trainer else 1
        
        for sample_idx in range(batch_size):
            true_tokens = batch['peptide_token'][sample_idx]
            
            mgf_stem = None
            if 'mgf_source_stem' in batch:
                ms = batch['mgf_source_stem']
                mgf_stem = ms[sample_idx] if isinstance(ms, list) else ms

            if 'file' in batch:
                base_sample_id = batch['file'][sample_idx] if isinstance(batch['file'], list) else batch['file']
                # Append rank under multi-GPU inference to avoid sample_id collisions on merge
                if world_size > 1:
                    sample_id = f"{base_sample_id}_rank_{rank}"
                else:
                    sample_id = str(base_sample_id)
            else:
                sample_id = f"batch_{batch_idx}_sample_{sample_idx}_rank_{rank}"
            
            true_aa = self.metrics_calculator._token_to_aa(true_tokens)
            true_peptide = self.metrics_calculator._aa_to_peptide(true_aa)
            
            beam_predictions = []
            for cand in topk_results[sample_idx]:
                pred_tokens = cand["sequence"]
                pred_aa = self.metrics_calculator._token_to_aa(pred_tokens)
                pred_peptide = self.metrics_calculator._aa_to_peptide(pred_aa)
                confidence = self.metrics_calculator.get_candidate_confidence(cand)
                
                beam_predictions.append({
                    "pred_peptide": pred_peptide,
                    "confidence": confidence,
                })
            
            self.predictions.append({
                "sample_id": sample_id,
                "true_peptide": true_peptide,
                "beam_predictions": beam_predictions,
                "num_beams": len(beam_predictions),
                "_mgf_source_stem": mgf_stem,
            })

    def on_test_epoch_end(self):
        rank = self.global_rank
        by_stem = defaultdict(list)
        for pred in self.predictions:
            stem = pred.get("_mgf_source_stem")
            key = stem if stem else "__single__"
            by_stem[key].append(pred)

        for stem, preds in by_stem.items():
            effective_stem = self._output_stem_override if self._output_stem_override else stem
            if effective_stem == "__single__":
                fname = f"predictions_rank_{rank}.jsonl"
            else:
                safe = _safe_result_basename(effective_stem)
                fname = f"{safe}_predictions_rank_{rank}.jsonl"
            result_path = os.path.join(self.result_dir, fname)
            with open(result_path, "w", encoding="utf-8") as f:
                for p in preds:
                    out = {k: v for k, v in p.items() if k != "_mgf_source_stem"}
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")

    def configure_optimizers(self):
        return None


def main(cfg: DictConfig):
    paths = _normalize_test_paths(cfg.datasets.test_paths)
    spectrum_files = _collect_mzml_mgf_files(paths)
    use_per_file = _per_file_inference_enabled(cfg) and len(spectrum_files) > 1

    if use_per_file:
        print(
            f"Running per-file inference (mzML/MGF): {len(spectrum_files)} files; "
            f"processing each file with an independent DataModule (load -> infer -> save)."
        )

    use_mps = torch.backends.mps.is_available()
    dm_kwargs = dict(
        num_workers=cfg.general.get("num_workers", cfg.train.num_workers),
        pin_memory=not use_mps and getattr(cfg.train, "pin_memory", True),
    )

    model = DenovoInferenceModule(cfg)

    trainer = Trainer(
        precision="32-true" if use_mps else "bf16-mixed",
        accelerator="auto",
        devices=cfg.general.gpus if torch.cuda.is_available() else 1,
        strategy="ddp" if torch.cuda.device_count() > 1 else "auto",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        max_epochs=1,
        num_sanity_val_steps=0,
    )

    if use_per_file:
        # Disambiguate colliding filename stems across different input directories
        stem_counts = defaultdict(int)
        for p in spectrum_files:
            stem_counts[os.path.splitext(os.path.basename(p))[0]] += 1
        stem_seen = defaultdict(int)

        for i, one_path in enumerate(spectrum_files):
            print(f"[{i + 1}/{len(spectrum_files)}] {one_path}")
            raw_stem = os.path.splitext(os.path.basename(one_path))[0]
            stem_seen[raw_stem] += 1
            if stem_counts[raw_stem] > 1:
                parent_tag = _safe_result_basename(os.path.basename(os.path.dirname(os.path.abspath(one_path))))
                model._output_stem_override = f"{raw_stem}_{parent_tag}_{stem_seen[raw_stem]:03d}"
            else:
                model._output_stem_override = None
            dcfg = OmegaConf.merge(
                cfg.datasets,
                OmegaConf.create({"test_paths": [one_path]}),
            )
            data_module = PretrainDataModule(dcfg, **dm_kwargs)
            trainer.test(model, datamodule=data_module)
            if not model.predictions:
                raise ValueError(f"No valid spectra were loaded from input file: {one_path}")
        model._output_stem_override = None
    else:
        model._output_stem_override = None
        data_module = PretrainDataModule(cfg.datasets, **dm_kwargs)
        trainer.test(model, datamodule=data_module)
        if not model.predictions:
            raise ValueError(f"No valid spectra were loaded from input paths: {paths}")


if __name__ == "__main__":
    from hydra.main import main as hydra_main

    @hydra_main(version_base='1.3', config_path='../../../configs', config_name='config')
    def run_main(cfg: DictConfig):
        main(cfg)

    run_main()

