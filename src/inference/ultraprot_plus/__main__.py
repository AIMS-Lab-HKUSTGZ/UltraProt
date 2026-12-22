from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified identity-blind UltraProt+ inference & rescoring")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Validate an ultraprot-plus-input-v1 bundle")
    validate.add_argument("--input", type=Path, required=True)

    score = sub.add_parser("teacher-forcing", help="Compute frozen decoder teacher-forced log probabilities")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--model-config", type=Path, required=True)
    score.add_argument("--device", default="cuda:0")
    score.add_argument("--candidate-batch-size", type=int, default=64)
    score.add_argument("--spectrum-batch-size", type=int, default=8)

    complete = sub.add_parser("complete-evidence", help="Compute physical, spectral-cosine, and per-run RT evidence features")
    complete.add_argument("--input", type=Path, required=True, help="Path to input_manifest.json")
    complete.add_argument("--source-map", type=Path, required=True, help="Parquet mapping candidate_id -> source_run")
    complete.add_argument("--tf-dir", type=Path, required=True, help="Output directory from teacher-forcing")
    complete.add_argument("--output", type=Path, required=True, help="Output directory for completed evidence")
    complete.add_argument("--checkpoint", type=Path, required=True, help="Pretrained checkpoint (weights/ultraprot_pretrain.pt)")
    complete.add_argument("--rt-checkpoint", type=Path, required=True, help="RT checkpoint (weights/ultraprot_rt.pt)")
    complete.add_argument("--simulation-checkpoint", type=Path, required=True, help="Intensity checkpoint (weights/ultraprot_intensity.pt)")
    complete.add_argument("--model-config", type=Path, required=True, help="Model YAML config")
    complete.add_argument("--context", type=Path, default=None, help="Optional spectrum context parquet with fragment_analyzer")
    complete.add_argument("--device", default="cuda:0")
    complete.add_argument("--batch-size", type=int, default=256)

    rescore = sub.add_parser("rescore", help="Run within-RAW CatBoost consensus rescoring (Algorithm S1)")
    rescore.add_argument("--evidence", type=Path, required=True, help="Parquet/TSV/CSV table with the 9 evidence features")
    rescore.add_argument("--output", type=Path, required=True, help="Output parquet or TSV path")
    rescore.add_argument("--run-col", default="source_run", help="Column identifying source RAW run")
    rescore.add_argument("--spectrum-col", default="spectrum_id", help="Column identifying spectrum")
    rescore.add_argument("--summary-json", type=Path, default=None, help="Optional JSON receipt path")
    rescore.add_argument("--allow-single-run", action="store_true", help="Explicitly allow a single-run table without source_run")

    args = parser.parse_args()

    if args.command == "rescore":
        import pandas as pd
        from .rescoring import rescore_runs

        suffix = args.evidence.suffix.lower()
        if suffix == ".parquet":
            df = pd.read_parquet(args.evidence)
        elif suffix == ".tsv":
            df = pd.read_csv(args.evidence, sep="\t")
        else:
            df = pd.read_csv(args.evidence)

        scored, summaries = rescore_runs(
            df,
            run_col=args.run_col,
            spectrum_col=args.spectrum_col,
            allow_single_run_fallback=args.allow_single_run,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".parquet":
            scored.to_parquet(args.output, index=False)
        elif args.output.suffix.lower() == ".tsv":
            scored.to_csv(args.output, sep="\t", index=False)
        else:
            scored.to_csv(args.output, index=False)

        payload = {"status": "RESCORING_COMPLETE", "rows": len(scored), "runs": summaries}
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
        return

    from .schema import load_bundle, sha256

    if args.command == "validate":
        _, spectra, candidates = load_bundle(args.input)
        print(json.dumps({"status": "VALID_INPUT", "spectra": spectra.height, "candidates": candidates.height}))
        return

    if args.command == "complete-evidence":
        from omegaconf import OmegaConf
        from src.models.ultraprot import UltraProt
        from src.utils.ckpt_loader import CheckpointLoader
        from src.utils.constants import AA_TO_IDX
        from .evidence import FrozenEvidenceModels

        base_model = UltraProt(**OmegaConf.load(args.model_config))
        CheckpointLoader.load_model_only(str(args.checkpoint), base_model, model_key="model", strict=True)
        models = FrozenEvidenceModels(
            base_model=base_model,
            rt_checkpoint=args.rt_checkpoint,
            simulation_checkpoint=args.simulation_checkpoint,
            vocabulary=AA_TO_IDX,
            device=args.device,
        )
        receipt = models.complete(
            manifest=args.input,
            source_map_path=args.source_map,
            context_path=args.context,
            tf_dir=args.tf_dir,
            output=args.output,
            batch_size=args.batch_size,
        )
        print(json.dumps(receipt, indent=2))
        return

    import torch
    from omegaconf import OmegaConf
    from src.datasets.base_dataset import BaseMassSpecDataset
    from src.models.ultraprot import UltraProt
    from src.utils.ckpt_loader import CheckpointLoader
    from src.utils.constants import AA_TO_IDX
    from .pipeline import PREPROCESSING, teacher_forcing_bundle

    device = torch.device(args.device)
    model = UltraProt(**OmegaConf.load(args.model_config))
    CheckpointLoader.load_model_only(str(args.checkpoint), model, model_key="model", strict=True)
    model = model.to(device).eval().requires_grad_(False)
    if device.type == "mps":
        model.spectrum_encoder.transformer_encoder.use_nested_tensor = False
    provenance = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "model_config": str(args.model_config),
        "model_config_sha256": sha256(args.model_config),
        "torch": torch.__version__,
    }
    receipt = teacher_forcing_bundle(
        args.input,
        args.output,
        model,
        AA_TO_IDX,
        BaseMassSpecDataset(**PREPROCESSING),
        args.spectrum_batch_size,
        args.candidate_batch_size,
        provenance,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
