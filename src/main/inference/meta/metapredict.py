"""Main script for peptide property prediction (RT and CCS)."""
from pathlib import Path
import torch
from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig

from src.datasets.datamodule import PropertyDataModule
from src.models.ultraprot_property import UltraProtProperty
from src.utils.ckpt_loader import CheckpointLoader
from src.inference.property_prediction import (
    predict_properties,
    save_results_to_csv,
    calculate_mse_from_csv,
)


@hydra.main(version_base='1.3', config_path='../../../configs', config_name='config')
def main(cfg: DictConfig):
    """Run peptide property prediction and evaluate predictions against ground truth."""
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Resolve target property task ('rt' or 'ccs')
    task = getattr(cfg.datasets, 'task', 'rt')  # Defaults to 'rt'; options: 'rt' or 'ccs'
    assert task in ['rt', 'ccs'], f"task must be 'rt' or 'ccs', got '{task}'"
    
    # Resolve and validate task-specific checkpoint (prevent silent RT checkpoint use on CCS task)
    weights_path = Path(str(cfg.general.load_weights))
    if task == 'ccs' and weights_path.name == 'ultraprot_rt.pt':
        ccs_candidate = weights_path.with_name('ultraprot_ccs.pt')
        if ccs_candidate.exists():
            print(f"Info: task='ccs' requested with default RT weights; switching to {ccs_candidate}")
            weights_path = ccs_candidate
        else:
            raise ValueError(
                f"Task is 'ccs' but load_weights points to '{weights_path}'. "
                "Specify general.load_weights=weights/ultraprot_ccs.pt."
            )
    elif task == 'rt' and weights_path.name == 'ultraprot_ccs.pt':
        raise ValueError(
            f"Task is 'rt' but load_weights points to '{weights_path}'. "
            "Specify general.load_weights=weights/ultraprot_rt.pt."
        )

    # Load model
    print(f"Loading model (task: {task}) from {weights_path}...")
    model = UltraProtProperty(
        base_model=None,
        hidden_size=cfg.model.get("hidden_size", 768),
        med_config=cfg.model.get("med_config"),
        dropout=cfg.model.get("dropout", 0.1),
    )
    model = model.to(device)
    model.eval()
    model = CheckpointLoader.load_model_only(str(weights_path), model)

    
    # Load dataset
    print("Loading dataset...")
    dataModule = PropertyDataModule(
        cfg.datasets, 
        task=task,
        num_workers=cfg.train.num_workers, 
        pin_memory=torch.cuda.is_available() and getattr(cfg.train, "pin_memory", True)
    )
    test_loader = dataModule.test_dataloader()
    if len(test_loader.dataset) == 0:
        raise ValueError(f"Input CSV contains zero peptide rows: {cfg.datasets.test_path}")
    
    # Read normalization statistics from config (defaults to mean=0.0, std=1.0)
    if task == 'rt':
        # RT task: read iRT normalization parameters
        norm_mean = float(getattr(cfg.datasets, 'irt_mean', 0.0))
        norm_std = float(getattr(cfg.datasets, 'irt_std', 1.0))
        print(f"RT normalization parameters: mean={norm_mean:.6f}, std={norm_std:.6f}")
    else:  # task == 'ccs'
        # CCS task: read CCS normalization parameters
        norm_mean = float(getattr(cfg.datasets, 'ccs_mean', 0.0))
        norm_std = float(getattr(cfg.datasets, 'ccs_std', 1.0))
        print(f"CCS normalization parameters: mean={norm_mean:.6f}, std={norm_std:.6f}")
    
    # Run inference
    print(f"Running property prediction (task: {task})...")
    results = predict_properties(
        model=model,
        dataloader=test_loader,
        device=device,
        task=task,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    
    # Save predictions
    output_path = output_dir / "predicted_properties.csv"
    print(f"Saving results to {output_path}...")
    save_results_to_csv(results, output_path, task=task)
    
    print(f"Prediction complete: {len(results)} samples saved to {output_path}")
    
    # Compute evaluation metrics
    print("\n" + "="*60)
    print("Computing evaluation metrics...")
    print("="*60)
    metrics = calculate_mse_from_csv(output_path, task=task)
    
    print("\nEvaluation results:")
    print("-" * 60)
    if task == 'rt':
        eval_space = metrics.get("eval_space")
        if eval_space == "calibrated_rt":
            print("RT (Retention Time) calibrated prediction metrics:")
            print(f"  MAE (Mean Absolute Error):         {metrics['MAE_RT']:.4f} min (n={metrics['n_valid']})")
            print(f"  R² (Coefficient of Determination): {metrics['R²_RT']:.4f}")
        elif eval_space == "normalized_irt":
            print("RT prediction metrics (normalized iRT space; not calibrated to chromatographic minutes):")
            print(f"  MAE (Mean Absolute Error):         {metrics['MAE_RT']:.4f} normalized iRT (n={metrics['n_valid']})")
            print(f"  R² (Coefficient of Determination): {metrics['R²_RT']:.4f}")
        else:
            print("RT predictions exported in uncalibrated iRT space (column `irt_pred`).")
            print("  Minute-scale MAE is omitted because `rt_pred` is not calibrated to chromatographic minutes.")
            if "pearson_r_irt_vs_rt" in metrics:
                print(
                    f"  Scale-invariant Pearson r (irt_pred vs rt_true): "
                    f"{metrics['pearson_r_irt_vs_rt']:.4f} (n={metrics['n_paired_irt_rt']})"
                )
            print("  To calibrate iRT predictions to chromatographic minutes, run `calibrate_irt_to_rt_from_csv()`.")
    else:  # task == 'ccs'
        if metrics.get("MAE_CCS") is not None:
            print("CCS (Collisional Cross Section) prediction metrics:")
            print(f"  MAE (Mean Absolute Error):         {metrics['MAE_CCS']:.4f} Å² (n={metrics['n_valid']})")
            print(f"  R² (Coefficient of Determination): {metrics['R²_CCS']:.4f}")
        else:
            print("CCS predictions exported (no ground-truth `ccs` column available for metric evaluation).")
    print("-" * 60)


if __name__ == "__main__":
    main()

