"""Build a vector database of peptide embeddings for spectrum search."""
from pathlib import Path
import torch
from omegaconf import DictConfig, OmegaConf
import hydra
from torch.utils.data import DataLoader

from src.datasets.peptide_dataset import PeptideDataset
from src.inference.database_search.database_builder import build_database
from src.models.ultraprot import UltraProt
from src.utils.ckpt_loader import CheckpointLoader


@hydra.main(version_base='1.3', config_path='../../../configs', config_name='config')
def main(cfg: DictConfig):
    """Build the peptide embedding vector database."""
    # Device configuration
    use_fp16 = getattr(cfg.datasets, 'use_fp16', True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    database_dir = Path(getattr(cfg.datasets, 'database_dir', 'database'))
    
    # Load model
    print("Loading model...")
    model = UltraProt(**cfg.model)
    weights_path = cfg.general.get("load_weights") or cfg.general.get("test_only")
    model = CheckpointLoader.load_model_only(checkpoint_path=weights_path, model=model)
    model = model.to(device)
    model.eval()
    
    batch_size = getattr(cfg.datasets, 'batch_size', 512)
    
    # Load peptide dataset
    print("Loading peptide dataset...")
    ptm_cfg = cfg.datasets.get("ptm", None)
    if ptm_cfg is not None:
        ptm_cfg = OmegaConf.to_container(ptm_cfg, resolve=True)
    peptides_dataset = PeptideDataset(
        target_data_paths=cfg.datasets.target_database,
        deduplicate=getattr(cfg.datasets, 'deduplicate', True),
        show_progress=True,
        max_len=getattr(cfg.datasets, 'max_len', 50),
        ptm=ptm_cfg if ptm_cfg is not None else {},
    )
    
    # Create DataLoader
    peptide_loader = DataLoader(
        peptides_dataset,
        batch_size=batch_size,
        num_workers=getattr(cfg.datasets, 'n_workers', 16),
        shuffle=False,
        pin_memory=True,
    )
    
    # Build vector database
    print("Building database...")
    use_faiss = getattr(cfg.datasets, 'use_faiss', True)
    build_database(model, peptide_loader, device, database_dir, use_fp16=use_fp16, use_faiss=use_faiss)


if __name__ == "__main__":
    main()

