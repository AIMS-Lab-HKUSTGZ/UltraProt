from collections import defaultdict
import os
import random
import time
from typing import Dict, Iterator, List, Tuple, Union
import torch
import pyarrow.parquet as pq
from torch import Tensor
from torch.utils.data import IterableDataset, get_worker_info
from .base_dataset import BaseMassSpecDataset
from src.utils.constants import ACT_TO_IDX, NL_TO_IDX

class SpectrumDataset(BaseMassSpecDataset, IterableDataset):
    """Spectrum dataset class with adaptive row group size handling."""
    def __init__(
        self,
        data_paths: list[str],
        rank=0, 
        world_size=1,
        shuffle=True,
        mode="train",
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.data_paths = self._collect_files(data_paths)
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.mode = mode
        self.base_seed = int(kwargs.get("seed", 42))
        self.iteration_count = 0
        self.file_metadata = {}  # Per-file row group metadata
        self.all_row_groups = []  # All row groups as (path, rg_idx, size)
        self.row_group_sizes = []  # Row group sizes collected for statistics

        # Collect metadata and row group size statistics
        for path in self.data_paths:
            pf = pq.ParquetFile(path)
            metadata = pf.metadata
            rg_sizes = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
            self.file_metadata[path] = {
                "num_row_groups": metadata.num_row_groups,
                "num_rows": sum(rg_sizes),
                "row_group_sizes": rg_sizes  # Number of rows per row group
            }
            # Record (path, index, size) for every row group
            for idx, size in enumerate(rg_sizes):
                self.all_row_groups.append((path, idx, size))
                self.row_group_sizes.append(size)

        # Compute total sample count
        self.total_samples = sum(meta["num_rows"] for meta in self.file_metadata.values())

        # Automatically identify canonical row group size (most frequent size)
        self.canonical_size = self._determine_canonical_size()
        # Partition into canonical and non-canonical row groups
        self.canonical_rgs, self.abnormal_rgs = self._split_canonical_abnormal()

    def _determine_canonical_size(self) -> int:
        """Determine the canonical row group size (most frequent size)."""
        if not self.row_group_sizes:
            return 0  # Empty dataset
        # Count occurrences of each row group size
        size_counts = defaultdict(int)
        for size in self.row_group_sizes:
            size_counts[size] += 1
        # Return the most frequent size
        return max(size_counts.items(), key=lambda x: x[1])[0]

    def _split_canonical_abnormal(self) -> Tuple[List, List]:
        """Split row groups into canonical (size == canonical_size) and non-canonical groups."""
        canonical = []
        abnormal = []
        for rg in self.all_row_groups:
            path, idx, size = rg
            if size == self.canonical_size:
                canonical.append((path, idx))
            else:
                abnormal.append((path, idx))
        return canonical, abnormal

    def _collect_files(self, paths):
        file_list = []
        for path in paths:
            if os.path.isdir(path):
                file_list.extend([
                    os.path.join(path, f) 
                    for f in os.listdir(path) 
                    if f.endswith('.parquet')
                ])
            else:
                file_list.append(path)
        return sorted(file_list)
            
    def __iter__(self) -> Iterator[Dict]:
        worker_info = get_worker_info()
        num_workers = worker_info.num_workers if worker_info else 1
        worker_id = worker_info.id if worker_info else 0
        
        # Compute global worker count and ID
        total_workers = self.world_size * num_workers
        global_worker_id = self.rank * num_workers + worker_id
        
        # Deterministic epoch seed shared across all workers (avoids time.time() drift across forked workers)
        seed = self.base_seed + self.iteration_count if self.shuffle else 0

        # Process canonical row groups via row-group-level sharding
        canonical_rgs = self.canonical_rgs.copy()
        if self.shuffle:
            rng_canonical = random.Random(seed)
            rng_canonical.shuffle(canonical_rgs)

        remainder = len(canonical_rgs) % total_workers
        full_groups = len(canonical_rgs) - remainder  

        # Distribute canonical row groups evenly across workers
        for idx in range(full_groups):
            if idx % total_workers == global_worker_id:
                path, rg_idx = canonical_rgs[idx]
                yield from self._process_row_group(path, rg_idx, seed=seed + idx)

        # Collect remainder row groups
        abnormal_samples = []
        for idx in range(full_groups, len(canonical_rgs)):
            path, rg_idx = canonical_rgs[idx]
            samples = list(self._process_row_group(path, rg_idx, seed=seed + idx))
            abnormal_samples.extend(samples)

        # Collect non-canonical row groups
        for idx, (path, rg_idx) in enumerate(self.abnormal_rgs):
            # Read all samples from the non-canonical row group
            row_group_samples = list(self._process_row_group(
                path, rg_idx, seed=seed + idx
            ))
            abnormal_samples.extend(row_group_samples)
        
        # Shuffle remainder and non-canonical samples
        if self.shuffle and abnormal_samples:
            rng_abnormal = random.Random(seed + len(self.abnormal_rgs))
            rng_abnormal.shuffle(abnormal_samples)
        
        # Distribute remainder and non-canonical samples across workers
        total_abnormal = len(abnormal_samples)
        if total_abnormal > 0:
            base = total_abnormal // total_workers
            extra = total_abnormal % total_workers
            start = global_worker_id * base + min(global_worker_id, extra)
            end = start + base + (1 if global_worker_id < extra else 0)
            for sample in abnormal_samples[start:end]:
                yield sample

        # Increment iteration counter to vary the shuffle seed across epochs
        if self.shuffle:
            self.iteration_count += 1

    def __len__(self) -> int:
        return self.total_samples // max(1, self.world_size)
    
    def _process_row_group(self, path, rg_idx, seed) -> Iterator[Dict]:
        """Process a single row group and yield samples (shuffled if enabled)."""
        pf = pq.ParquetFile(path)
        table = pf.read_row_group(rg_idx).to_pandas()
        columns = table.columns.tolist()
        indices = list(range(len(table)))
        if self.shuffle:
            # Shuffle samples within the row group
            rng_inner = random.Random(seed)
            rng_inner.shuffle(indices)
        for i in indices:
            item = {col: table[col].iloc[i] for col in columns}
            yield self._get_item(item)

    def _get_item(self, row) -> tuple[Tensor, float, int, Union[Tensor, list[str]], Union[Tensor, list[str]], int]:
        mz_array = torch.nan_to_num(torch.tensor(row["mz_array"]), nan=0.0)
        int_array = torch.nan_to_num(torch.tensor(row["intensity_array"]), nan=0.0)
        neutral_loss = row.get("neutral_loss", []) 
        ion_types = row.get("peak_types", [])
        
        pep_tokens, pep_attention_mask = self._process_peptide(
            row.get("modified_sequence", "")
        )
        
        # Filter spectrum peaks
        spectrum, filtered_indices = self._process_peaks(mz_array, int_array, row["precursor_mz"], row["precursor_charge"])
        spectrum_mask = (spectrum[:, 0] == 0)

        # Process ion types and neutral losses
        neutral_loss = [neutral_loss[idx] for idx in filtered_indices if idx < len(neutral_loss)]
        neutral_loss = [NL_TO_IDX.get(nl, -100) for nl in neutral_loss]
        neutral_loss = torch.tensor(neutral_loss, dtype=torch.long)
        
        ion_types = [ion_types[idx] for idx in filtered_indices if idx < len(ion_types)]    
        ion_types = torch.tensor(ion_types, dtype=torch.long)

        # Data augmentation
        if self.mode == "train" and torch.rand(1).item() < 0.3:
            valid_peak_indices = torch.where(spectrum[:, 0] != 0)[0]
            num_valid_peaks = len(valid_peak_indices)
            
            if num_valid_peaks > 0:
                max_mask_num = max(1, int(0.1 * num_valid_peaks)) 
                mask_num = torch.randint(0, max_mask_num + 1, (1,)).item()
                
                if mask_num > 0:
                    mask_indices = valid_peak_indices[torch.randperm(num_valid_peaks)[:mask_num]]
                    spectrum_mask[mask_indices] = True
                    ion_types[mask_indices] = -100
                    neutral_loss[mask_indices] = -100

        # Pad or truncate to fixed length
        neutral_loss = self._pad_or_truncate(neutral_loss, self.n_peaks, -100)
        ion_types = self._pad_or_truncate(ion_types, self.n_peaks, -100)

        return {
            'spectrum': spectrum,
            'spectrum_mask': spectrum_mask, 
            'precursor': torch.tensor([row["precursor_mz"], row["precursor_charge"]], dtype=torch.float32),
            'peptide_token': pep_tokens,
            'peptide_mask': pep_attention_mask, 
            'peptide': row.get('modified_sequence', ''),
            'act_type': ACT_TO_IDX[row.get("activation_type", "UNK")],
            'ion_types': ion_types,
            'neutral_loss': neutral_loss,
            'retention_time': torch.tensor(row['rtin_seconds'], dtype=torch.float32),
            'meta_info': (row['experiment_name'], row.get('modified_sequence', ''))
        }

    def _pad_or_truncate(self, tensor: Tensor, target_len: int, pad_val: int) -> Tensor:
        """Pad or truncate a tensor to the target length."""
        if len(tensor) >= target_len:
            return tensor[:target_len]
        padding = torch.full((target_len - len(tensor),), pad_val, dtype=tensor.dtype)
        return torch.cat([tensor, padding], dim=0)