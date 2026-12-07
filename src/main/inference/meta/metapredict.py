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
    
    # Load model
    print(f"Loading model (task: {task})...")
    model = UltraProtProperty(
        base_model=None,
        hidden_size=cfg.model.get("hidden_size", 768),
        med_config=cfg.model.get("med_config"),
        dropout=cfg.model.get("dropout", 0.1),
    )
    model = model.to(device)
    model.eval()
    model = CheckpointLoader.load_model_only(cfg.general.load_weights, model)

    
    # Load dataset
    print("Loading dataset...")
    dataModule = PropertyDataModule(
        cfg.datasets, 
        task=task,
        num_workers=cfg.train.num_workers, 
        pin_memory=getattr(cfg.train, "pin_memory", True)
    )
    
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
        dataloader=dataModule.test_dataloader(),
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
        print("RT (Retention Time) prediction metrics:")
        print(f"  MAE (Mean Absolute Error):         {metrics['MAE_RT']:.4f} min")
        print(f"  R² (Coefficient of Determination): {metrics['R²_RT']:.4f}")
    else:  # task == 'ccs'
        print("CCS (Collisional Cross Section) prediction metrics:")
        print(f"  MAE (Mean Absolute Error):         {metrics['MAE_CCS']:.4f} Å²")
        print(f"  R² (Coefficient of Determination): {metrics['R²_CCS']:.4f}")
    print("-" * 60)


if __name__ == "__main__":
    main()

