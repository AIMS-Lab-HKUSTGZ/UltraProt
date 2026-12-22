"""Peptide dataset for mass spectrum simulation, loading sequences, charges, and instrument parameters."""
from pathlib import Path
from typing import Iterator, List, Optional
import pandas as pd
import torch
from torch.utils.data import IterableDataset, get_worker_info
from src.utils.constants import ACT_TO_IDX, AA_TO_IDX
from .base_dataset import BaseMassSpecDataset
from src.utils.peptide_utils import process_peptide_with_modifications


class SimulationPeptideDataset(BaseMassSpecDataset, IterableDataset):
    """Iterable dataset for peptide inputs used in mass spectrum simulation."""
    
    SUPPORTED_EXTS = {".txt", ".tsv", ".csv", ".parquet"}
    
    def __init__(
        self,
        data_paths: List[str],
        rank: int = 0,
        world_size: int = 1,
        default_charge: int = 2,
        default_act_type: str = "HCD",
        default_nce: float = 0.25,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rank = rank
        self.world_size = max(1, world_size)
        self.default_charge = default_charge
        self.default_act_type = default_act_type
        self.default_nce = default_nce
        
        self.data_paths = self._expand_paths(data_paths)
        self.data = self._load_data()
        self.total_samples = len(self.data)
    
    def _expand_paths(self, data_paths: List[str]) -> List[Path]:
        expanded = []
        for raw_path in data_paths:
            path = Path(raw_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Data path not found: {path}")
            if path.is_dir():
                for file in sorted(path.iterdir()):
                    if file.suffix.lower() in self.SUPPORTED_EXTS:
                        expanded.append(file)
            else:
                if path.suffix.lower() not in self.SUPPORTED_EXTS:
                    raise ValueError(f"Unsupported file type: {path}")
                expanded.append(path)
        if not expanded:
            raise ValueError("No valid data files were found.")
        return expanded
    
    def _load_data(self) -> List[dict]:
        """Load peptide records from tabular files (expected columns: peptide, charge, precursor_mz)."""
        data = []
        
        for path in self.data_paths:
            suffix = path.suffix.lower()
            
            if suffix == ".parquet":
                df = pd.read_parquet(path)
            elif suffix in {".csv", ".tsv"}:
                sep = "," if suffix == ".csv" else "\t"
                df = pd.read_csv(path, sep=sep)
            else:
                raise ValueError(f"Unsupported file format: {path}")
            
            # Read required and optional columns
            for idx, row in df.iterrows():
                peptide = str(row["peptide"]).strip()
                charge = int(row["charge"])
                precursor_mz = float(row["precursor_mz"])
                act_raw = row.get("ActivationType", row.get("activation", self.default_act_type))
                if pd.isna(act_raw) or not str(act_raw).strip():
                    act_raw = self.default_act_type
                act_type = ACT_TO_IDX.get(str(act_raw).strip().upper(), ACT_TO_IDX.get(self.default_act_type, 0))
                # Read NCE if present (supports both "NCE" and "nce"); otherwise fall back to default_nce
                nce_raw = row["NCE"] if "NCE" in row else (row["nce"] if "nce" in row else self.default_nce)
                nce = float(nce_raw) if not pd.isna(nce_raw) else self.default_nce
                # Read scan_id if present; otherwise use an empty string
                scan_id = str(row.get("scan_id", "")).strip() if "scan_id" in row else ""
                
                data.append({
                    "scan_id": scan_id,
                    "peptide": peptide,
                    "charge": charge,
                    "act_type": act_type,
                    "precursor_mz": precursor_mz,
                    "nce": nce,
                })
        
        return data
    
    def __len__(self) -> int:
        return (self.total_samples + self.world_size - 1) // self.world_size
    
    def __iter__(self) -> Iterator[dict]:
        worker = get_worker_info()
        if worker is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker.id
            num_workers = worker.num_workers
        
        total_workers = self.world_size * num_workers
        global_worker_id = self.rank * num_workers + worker_id
        
        for idx in range(global_worker_id, self.total_samples, total_workers):
            yield self._get_item(self.data[idx])
    
    def _get_item(self, row: dict) -> dict:
        """Process a single sample dictionary."""
        scan_id = row.get("scan_id", "")
        peptide = row["peptide"]
        charge = row["charge"]
        act_type = row["act_type"]
        precursor_mz = row["precursor_mz"]
        nce = row.get("nce", self.default_nce)
        
        # Tokenize peptide sequence with modification handling
        processed = process_peptide_with_modifications(
            peptide, max_len=self.max_len, skip_unsupported=True
        )
        if processed is None:
            raise ValueError(f"Unsupported peptide sequence or modification for simulation: '{peptide}'")
        peptide_tokens, peptide_mask = processed
        
        return {
            "scan_id": scan_id,
            "peptide_token": peptide_tokens,
            "peptide_mask": peptide_mask,
            "peptide": peptide,
            "precursor": torch.tensor([precursor_mz, float(charge)], dtype=torch.float32),
            "act_type": torch.tensor(act_type, dtype=torch.long),
            "nce": torch.tensor(nce, dtype=torch.float32),
        }

