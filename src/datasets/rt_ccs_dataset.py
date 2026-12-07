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
        # Check whether scaled target columns are present
        self.has_ccs_scaled = 'ccs_scaled' in self.df.columns
        self.has_irt_scaled = 'irt_scaled' in self.df.columns

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        peptide_token, peptide_mask = self._process_peptide(row['sequence'])
        result = {
            'peptide': row['sequence'],
            'peptide_token': peptide_token,
            'peptide_mask': peptide_mask,
            'retention_time': torch.tensor(row['retention_time'], dtype=torch.float32),
            'irt': torch.tensor(row['irt'] if self.has_irt_scaled else row['retention_time'], dtype=torch.float32),
            'irt_normalized': torch.tensor(row['irt_scaled'] if self.has_irt_scaled else row['retention_time'], dtype=torch.float32),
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
        # Check whether scaled CCS column is present
        self.has_ccs_scaled = 'ccs_scaled' in self.df.columns

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        peptide_token, peptide_mask = self._process_peptide(row['sequence'])
        ccs_norm_value = row['ccs_scaled'] if self.has_ccs_scaled else row['ccs']
        
        result = {
            'peptide': row['sequence'],
            'peptide_token': peptide_token,
            'peptide_mask': peptide_mask,
            'charge': torch.tensor(row['charge'], dtype=torch.long),
            'ccs': torch.tensor(row['ccs'], dtype=torch.float32),
            'ccs_normalized': torch.tensor(ccs_norm_value, dtype=torch.float32),
        }
        
        return result