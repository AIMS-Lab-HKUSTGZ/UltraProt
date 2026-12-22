"""Datasets for retention time (RT) and collisional cross-section (CCS) prediction."""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from .base_dataset import BaseMassSpecDataset


class RTDataset(BaseMassSpecDataset, Dataset):
    """Retention time (RT) prediction dataset."""
    
    def __init__(
        self,
        csv_file: str,
        max_len: int = 50,
        use_scaled: bool = True,
        **kwargs
    ):
        super().__init__(max_len=max_len, **kwargs)
        
        self.df = pd.read_csv(csv_file)
        self.use_scaled = use_scaled
        # Check which target columns are present (never substitute raw minutes into iRT columns)
        self.has_rt = 'retention_time' in self.df.columns
        self.has_irt = 'irt' in self.df.columns
        self.has_irt_scaled = 'irt_scaled' in self.df.columns

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        peptide_token, peptide_mask = self._process_peptide(row['sequence'])
        rt_val = float(row['retention_time']) if self.has_rt and pd.notna(row['retention_time']) else float('nan')
        irt_val = float(row['irt']) if self.has_irt and pd.notna(row['irt']) else float('nan')
        irt_scaled_val = float(row['irt_scaled']) if self.has_irt_scaled and pd.notna(row['irt_scaled']) else float('nan')
        result = {
            'peptide': row['sequence'],
            'peptide_token': peptide_token,
            'peptide_mask': peptide_mask,
            'retention_time': torch.tensor(rt_val, dtype=torch.float32),
            'irt': torch.tensor(irt_val, dtype=torch.float32),
            'irt_normalized': torch.tensor(irt_scaled_val, dtype=torch.float32),
        }
        return result


class CCSDataset(BaseMassSpecDataset, Dataset):
    """Collisional cross-section (CCS) prediction dataset."""
    
    def __init__(
        self,
        csv_file: str,
        max_len: int = 50,
        use_scaled: bool = True,
        **kwargs
    ):
        super().__init__(max_len=max_len, **kwargs)
        
        self.df = pd.read_csv(csv_file)
        self.use_scaled = use_scaled
        # Check which target columns are present (never copy raw Å² CCS into ccs_normalized)
        self.has_ccs = 'ccs' in self.df.columns
        self.has_ccs_scaled = 'ccs_scaled' in self.df.columns

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        peptide_token, peptide_mask = self._process_peptide(row['sequence'])
        ccs_val = float(row['ccs']) if self.has_ccs and pd.notna(row['ccs']) else float('nan')
        ccs_norm_val = float(row['ccs_scaled']) if self.has_ccs_scaled and pd.notna(row['ccs_scaled']) else float('nan')
        
        result = {
            'peptide': row['sequence'],
            'peptide_token': peptide_token,
            'peptide_mask': peptide_mask,
            'charge': torch.tensor(int(row['charge']), dtype=torch.long),
            'ccs': torch.tensor(ccs_val, dtype=torch.float32),
            'ccs_normalized': torch.tensor(ccs_norm_val, dtype=torch.float32),
        }
        
        return result