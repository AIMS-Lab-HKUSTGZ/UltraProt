"""Main script for tandem mass spectrum simulation inference."""
from pathlib import Path
import torch
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.core.hydra_config import HydraConfig
from torch.utils.data import DataLoader

from src.datasets.simulation_peptide_dataset import SimulationPeptideDataset
from src.models.ultraprot_simu import UltraProtSimu
from src.utils.ckpt_loader import CheckpointLoader
from src.inference.spectrum_simulation.simulation import simulate_spectra, save_results_to_mgf


@hydra.main(version_base='1.3', config_path='../../../configs', config_name='config')
def main(cfg: DictConfig):
    """Run spectrum simulation inference and export simulated spectra to MGF."""
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print("Loading model...")
    model = UltraProtSimu(
        base_model=None,
        hidden_size=cfg.model.get("hidden_size", 768),
        min_mz=cfg.datasets.get("min_mz", 50.0),
        max_mz=cfg.datasets.get("max_mz", 2500.0),
        bin_size=cfg.datasets.get("bin_size", 0.1),
        max_len=cfg.datasets.get("max_len", 50),
        max_by_charge=cfg.model.get("max_by_charge", 3),
        neutral_loss_types=cfg.model.get("neutral_loss_types", ["None", "H2O", "NH3"]),
        med_config=cfg.model.get("med_config"),
    )
    model = model.to(device)
    model.eval()
    model = CheckpointLoader.load_model_only(cfg.general.load_weights, model)

    
    # Load dataset
    print("Loading dataset...")
    data_paths_raw = cfg.datasets.get("test_paths") or cfg.datasets.get("train_paths", [])
    if OmegaConf.is_list(data_paths_raw):
        data_paths = [str(Path(d)) for d in OmegaConf.to_container(data_paths_raw, resolve=True)]
    else:
        data_paths = [str(Path(data_paths_raw))]
    
    dataset = SimulationPeptideDataset(
        data_paths=data_paths,
        rank=0,
        world_size=1,
        default_charge=cfg.datasets.get("default_charge", 2),
        default_act_type=cfg.datasets.get("default_act_type", "HCD"),
        default_nce=cfg.datasets.get("default_nce", 0.25),
        min_mz=cfg.datasets.get("min_mz", 50.0),
        max_mz=cfg.datasets.get("max_mz", 2500.0),
        max_len=cfg.datasets.get("max_len", 50),
    )
    
    if dataset.total_samples == 0:
        raise ValueError(f"Simulation input contains zero peptide rows: {data_paths}")

    # Keep num_workers=0 so IterableDataset output order matches input row order deterministically
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.datasets.get("eval_batch_size", 32),
        num_workers=0,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    
    # Run spectrum simulation
    print("Simulating spectra...")
    results = simulate_spectra(
        model=model,
        dataloader=dataloader,
        device=device,
        threshold=cfg.general.get("intensity_threshold", 0.01),
        max_len=cfg.datasets.get("max_len", 50),
        max_by_charge=cfg.model.get("max_by_charge", 3),
        neutral_loss_types=cfg.model.get("neutral_loss_types", ["H2O", "NH3"]),  # Note: exclude "None"
        num_workers=cfg.general.get("num_workers", None),  # None uses all available CPU cores
    )
    
    # Save results to MGF
    output_path = output_dir / "simulated_spectra.mgf"
    print(f"Saving results to {output_path}...")
    save_results_to_mgf(results, output_path)
    
    print(f"Simulation complete: generated {len(results)} spectra, saved to {output_path}")


if __name__ == "__main__":
    main()

