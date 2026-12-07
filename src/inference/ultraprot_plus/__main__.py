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

    rescore = sub.add_parser("rescore", help="Run within-RAW CatBoost consensus rescoring (Algorithm S1)")
    rescore.add_argument("--evidence", type=Path, required=True, help="Parquet/TSV/CSV table with the 9 evidence features")
    rescore.add_argument("--output", type=Path, required=True, help="Output parquet or TSV path")
    rescore.add_argument("--run-col", default="source_run", help="Column identifying source RAW run")
    rescore.add_argument("--spectrum-col", default="spectrum_id", help="Column identifying spectrum")
    rescore.add_argument("--summary-json", type=Path, default=None, help="Optional JSON receipt path")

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

        scored, summaries = rescore_runs(df, run_col=args.run_col, spectrum_col=args.spectrum_col)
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

    import torch
    from omegaconf import OmegaConf
    from src.datasets.base_dataset import BaseMassSpecDataset
    from src.models.ultraprot import UltraProt
    from src.utils.ckpt_loader import CheckpointLoader
    from src.utils.constants import AA_TO_IDX
    from .pipeline import PREPROCESSING, teacher_forcing_bundle

    model = UltraProt(**OmegaConf.load(args.model_config))
    CheckpointLoader.load_model_only(str(args.checkpoint), model, model_key="model", strict=True)
    model = model.to(args.device).eval().requires_grad_(False)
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
