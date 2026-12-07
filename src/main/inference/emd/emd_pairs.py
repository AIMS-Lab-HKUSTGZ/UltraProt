"""Main script for computing spectrum-peptide Earth Mover's Distance (EMD) pairs using PretrainDataModule."""

import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.inference.emd_clustering import (  # noqa: E402
    compute_spectrum_peptide_emd_pairs_from_datamodule,
)


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="config")
def main(cfg: DictConfig):
    # Use the active Hydra output directory as the output root
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Allow overriding the output subdirectory via configuration
    subdir = getattr(cfg.datasets, "emd_subdir", "emd_pairs")
    out_dir = output_dir / subdir

    # DataLoader settings
    num_workers = getattr(cfg.datasets, "n_workers", 4)
    pin_memory = getattr(cfg.datasets, "pin_memory", True)

    # EMD settings (overridable in the datasets configuration)
    max_peaks = getattr(cfg.datasets, "emd_max_peaks", None)
    mz_min = getattr(cfg.datasets, "emd_mz_min", None)
    mz_max = getattr(cfg.datasets, "emd_mz_max", None)
    intensity_power = getattr(cfg.datasets, "emd_intensity_power", 1.0)
    max_charge = getattr(cfg.datasets, "emd_max_charge", 3)
    ion_mz_tolerance_merge = getattr(cfg.datasets, "emd_ion_mz_tolerance_merge", None)

    paths = compute_spectrum_peptide_emd_pairs_from_datamodule(
        cfg_datasets=cfg.datasets,
        num_workers=num_workers,
        pin_memory=pin_memory,
        out_dir=out_dir,
        max_peaks=max_peaks,
        mz_min=mz_min,
        mz_max=mz_max,
        intensity_power=intensity_power,
        max_charge=max_charge,
        ion_mz_tolerance_merge=ion_mz_tolerance_merge,
    )

    print("EMD computation complete:")
    for k, v in paths.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

