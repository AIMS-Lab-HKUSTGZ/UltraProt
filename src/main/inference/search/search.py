"""Main script for spectrum-to-database vector search."""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from pathlib import Path
import torch
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.core.hydra_config import HydraConfig
from torch.utils.data import DataLoader

from src.datasets.mgf_dataset import MGFDataset
from src.inference.database_search.embedding_computer import compute_spectrum_embeddings
from src.inference.database_search.database_searcher import DatabaseSearcher
from src.models.ultraprot import UltraProt
from src.utils.ckpt_loader import CheckpointLoader


@hydra.main(version_base='1.3', config_path='../../../configs', config_name='config')
def main(cfg: DictConfig):
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    database_dir = Path(getattr(cfg.datasets, 'database_dir', 'database'))
    
    # Load model
    model = UltraProt(**cfg.model)
    weights_path = cfg.general.get("load_weights") or cfg.general.get("test_only")
    model = CheckpointLoader.load_model_only(checkpoint_path=weights_path, model=model)
    model = model.to(device)
    model.eval()
    
    # Initialize database searcher
    searcher = DatabaseSearcher(
        database_dir=database_dir,
        use_gpu=getattr(cfg.datasets, 'use_gpu', True),
        gpu_id=getattr(cfg.datasets, 'gpu_id', 0)
    )
    
    # Load spectrum dataset
    data_dir_raw = cfg.datasets.data_dir
    if OmegaConf.is_list(data_dir_raw):
        data_dir_list = [str(Path(d)) for d in OmegaConf.to_container(data_dir_raw, resolve=True)]
    else:
        data_dir_list = [str(Path(data_dir_raw))]
    dataset = MGFDataset(data_paths=data_dir_list, **cfg.datasets)
    
    spectrum_loader = DataLoader(
        dataset,
        batch_size=getattr(cfg.datasets, 'batch_size', 512),
        num_workers=cfg.general.get("num_workers", getattr(cfg.datasets, 'n_workers', 0)),
        shuffle=False,
        pin_memory=True
    )
    
    # Compute spectrum embeddings
    spectrum_embeddings, spectrum_metadata = compute_spectrum_embeddings(
        model, spectrum_loader, device,
        use_fp16=getattr(cfg.datasets, 'use_fp16', True),
    )
    
    # Execute database search
    hits = searcher.search(
        spectrum_embeddings=spectrum_embeddings,
        spectrum_metadata=spectrum_metadata,
        top_k=getattr(cfg.datasets, 'top_k', 10),
        use_mass_filter=getattr(cfg.datasets, 'mass_filter', False),
        ppm_tolerance=getattr(cfg.datasets, 'ppm', 10.0)
    )
    
    # Save results to the active output directory alongside logs
    output_path = output_dir / 'search_results.csv'
    csv_path = searcher.save_results(
        hits,
        output_path,
        apply_fdr_filter=(getattr(cfg.datasets, 'FDR', 0.01) > 0),
        fdr_threshold=getattr(cfg.datasets, 'FDR', 0.01)
    )
    print(f"Search complete: {csv_path}")


if __name__ == "__main__":
    main()

