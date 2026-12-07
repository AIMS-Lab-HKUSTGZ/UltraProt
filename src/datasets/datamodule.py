import copy
import os
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader 
from pytorch_lightning import LightningDataModule
from .mass_dataset import SpectrumDataset
from .mgf_dataset import MGFDataset
from .simulation_dataset import SpectrumSimulationDataset
from .simulation_theoretical_dataset import SpectrumSimulationTheoreticalDataset
from torch.utils.data import IterableDataset
from .rt_ccs_dataset import RTDataset, CCSDataset

class PretrainDataModule(LightningDataModule):
    def __init__(self, cfg, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.kwargs = kwargs
        self.kwargs.pop('batch_size', None)

    def setup(self, stage=None):
        pass
    
        
    def _detect_file_format(self, data_paths):
        """
        Detect the file format of the given data paths and return the dataset type.
        Supported formats: .parquet -> SpectrumDataset, .mzml/.mgf -> MGFDataset.
        """
        # Normalize input into a list of paths
        if isinstance(data_paths, str):
            paths_to_check = [data_paths]
        else:
            try:
                paths_to_check = list(data_paths)
                if len(paths_to_check) == 0:
                    raise ValueError("Data path list is empty.")
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Unsupported data path format: {type(data_paths)}."
                )

        # Supported file extensions
        parquet_exts = {'.parquet'}
        mzml_mgf_exts = {'.mzml', '.mgf'}
        all_supported_exts = parquet_exts | mzml_mgf_exts

        # Find the first file with a supported format
        found_file = None
        found_ext = None

        for path in paths_to_check:
            path_obj = Path(path)
            file_ext = path_obj.suffix.lower()

            # Use matching extension directly (file existence is validated by the dataset class)
            if file_ext in all_supported_exts:
                found_file = path
                found_ext = file_ext
                break

            # Search recursively if the path is a directory
            if os.path.isdir(path):
                for root, dirs, files in os.walk(path):
                    for file in files:
                        file_ext = Path(file).suffix.lower()
                        if file_ext in all_supported_exts:
                            found_file = os.path.join(root, file)
                            found_ext = file_ext
                            break
                    if found_file:
                        break
                if found_file:
                    break

        if not found_file:
            raise ValueError(
                f"No files with a supported format were found in: {paths_to_check}\n"
                f"Supported formats: .parquet (SpectrumDataset), .mzml/.mgf (MGFDataset)\n"
                f"Hint: verify that the file paths are correct and that the files exist."
            )

        if found_ext == '.parquet':
            return 'parquet'
        elif found_ext in mzml_mgf_exts:
            return 'mzml_mgf'
        else:
            raise ValueError(f"Unknown file format: {found_ext}")

    def _create_dataset(self, data_paths, shuffle, stage):
        """
        Adaptively instantiate the appropriate dataset class based on file format.
        """
        file_format = self._detect_file_format(data_paths)

        if file_format == 'parquet':
            # Use SpectrumDataset (supports multi-GPU distributed training)
            try:
                rank = self.trainer.global_rank
                world_size = self.trainer.world_size
            except AttributeError:
                rank = 0
                world_size = 1

            return SpectrumDataset(
                data_paths,
                rank=rank,
                world_size=world_size,
                shuffle=shuffle,
                mode=stage,
                **self.cfg
            )
        elif file_format == 'mzml_mgf':
            return MGFDataset(
                data_paths,
                **self.cfg
            )
        else:
            raise ValueError(f"Unknown file format: {file_format}")

    
    def train_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(self.cfg.train_paths, shuffle=True, stage='train')
        # Determine if shuffling is possible
        shuffle = not isinstance(dataset, IterableDataset)
        shuffle &= self.kwargs.get('sampler', None) is None
        shuffle &= self.kwargs.get('batch_sampler', None) is None
        return DataLoader(
            dataset, 
            shuffle=shuffle, 
            batch_size=self.cfg.train_batch_size, 
            drop_last=True, 
            **self.kwargs
        )

    def val_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.val_paths, shuffle=False, stage='val'), 
            shuffle=False, 
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )
    
    def test_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.test_paths, shuffle=False, stage='test'), 
            shuffle=False, 
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )


class SimulationDataModule(LightningDataModule):
    """Data module for mass spectrum simulation training."""
    
    def __init__(self, cfg, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.kwargs = kwargs
        self.kwargs.pop('batch_size', None)
    
    def setup(self, stage=None):
        pass
    
    def _create_dataset(self, data_paths, shuffle, stage):
        """Create dataset instance."""
        try:
            rank = self.trainer.global_rank
            world_size = self.trainer.world_size
        except AttributeError:
            rank = 0
            world_size = 1
        
        # Retrieve m/z-related parameters from configuration
        min_mz = getattr(self.cfg, 'min_mz', 50.0)
        max_mz = getattr(self.cfg, 'max_mz', 2000.0)
        bin_size = getattr(self.cfg, 'bin_size', 0.1)
        intensity_bins = getattr(self.cfg, 'intensity_bins', 20)
        
        return SpectrumSimulationDataset(
            data_paths,
            rank=rank,
            world_size=world_size,
            shuffle=shuffle,
            mode=stage,
            min_mz=min_mz,
            max_mz=max_mz,
            bin_size=bin_size,
            intensity_bins=intensity_bins,
            **{k: v for k, v in self.cfg.items() if k not in ['train_paths', 'val_paths', 'test_paths', 'train_batch_size', 'eval_batch_size', 'min_mz', 'max_mz', 'bin_size', 'intensity_bins']}
        )
    
    def train_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(self.cfg.train_paths, shuffle=True, stage='train')
        shuffle = not isinstance(dataset, IterableDataset)
        shuffle &= self.kwargs.get('sampler', None) is None
        shuffle &= self.kwargs.get('batch_sampler', None) is None
        return DataLoader(
            dataset,
            shuffle=shuffle,
            batch_size=self.cfg.train_batch_size,
            drop_last=True,
            **self.kwargs
        )
    
    def val_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.val_paths, shuffle=False, stage='val'),
            shuffle=False,
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )
    
    def test_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.test_paths, shuffle=False, stage='test'),
            shuffle=False,
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )


class SimulationTheoreticalDataModule(LightningDataModule):
    """Data module for theoretical spectrum simulation training."""

    def __init__(self, cfg, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.kwargs = kwargs
        self.kwargs.pop('batch_size', None)

    def setup(self, stage=None):
        pass

    def _create_dataset(self, data_paths, shuffle, stage):
        try:
            rank = self.trainer.global_rank
            world_size = self.trainer.world_size
        except AttributeError:
            rank = 0
            world_size = 1

        min_mz = getattr(self.cfg, 'min_mz', 50.0)
        max_mz = getattr(self.cfg, 'max_mz', 2000.0)
        bin_size = getattr(self.cfg, 'bin_size', 0.1)

        return SpectrumSimulationTheoreticalDataset(
            data_paths,
            rank=rank,
            world_size=world_size,
            shuffle=shuffle,
            mode=stage,
            min_mz=min_mz,
            max_mz=max_mz,
            bin_size=bin_size,
            **{k: v for k, v in self.cfg.items() if k not in ['train_paths', 'val_paths', 'test_paths', 'train_batch_size', 'eval_batch_size', 'min_mz', 'max_mz', 'bin_size']}
        )

    def train_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(self.cfg.train_paths, shuffle=True, stage='train')
        shuffle = not isinstance(dataset, IterableDataset)
        shuffle &= self.kwargs.get('sampler', None) is None
        shuffle &= self.kwargs.get('batch_sampler', None) is None
        return DataLoader(
            dataset,
            shuffle=shuffle,
            batch_size=self.cfg.train_batch_size,
            drop_last=True,
            **self.kwargs
        )

    def val_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.val_paths, shuffle=False, stage='val'),
            shuffle=False,
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )

    def test_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.test_paths, shuffle=False, stage='test'),
            shuffle=False,
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )


class PropertyDataModule(LightningDataModule):
    """Data module for retention time (RT) and collisional cross-section (CCS) prediction."""
    
    def __init__(self, cfg, task, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.kwargs = kwargs
        self.task = task
        self.kwargs.pop('batch_size', None)
    
    def _create_dataset(self, csv_file, stage):
        """Create dataset instance."""
        if self.task == 'rt':
            return RTDataset(csv_file=csv_file, **self.cfg)
        else:  # self.task == 'ccs'
            return CCSDataset(csv_file=csv_file, **self.cfg)
    
    def train_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(self.cfg.train_path, stage='train')
        return DataLoader(
            dataset,
            shuffle=True,
            batch_size=self.cfg.train_batch_size,
            drop_last=True,
            **self.kwargs
        )
    
    def val_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.val_path, stage='val'),
            shuffle=False,
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )
    
    def test_dataloader(self) -> DataLoader:
        kwargs = copy.copy(self.kwargs)
        kwargs.pop('sampler', None)
        kwargs.pop('batch_sampler', None)
        return DataLoader(
            self._create_dataset(self.cfg.test_path, stage='test'),
            shuffle=False,
            batch_size=self.cfg.eval_batch_size,
            **kwargs
        )
    