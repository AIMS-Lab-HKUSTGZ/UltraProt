"""
Dataset class supporting mzML and MGF formats with unified post-translational modification handling.

Supported features:
- .mzML files
- .mgf files
- Standardized conversion across modification notations (ProForma, Unimod, PSI-MOD, mass shifts, etc.)
"""

import os
import re
from typing import Dict, List, Tuple, Union
from pathlib import Path
import torch
import numpy as np
from torch import Tensor
from torch.utils.data import Dataset
from pyteomics import mgf, mzml
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from .base_dataset import BaseMassSpecDataset
from src.utils.constants import RESIDUE_MASSES, ACT_TO_IDX, NL_TO_IDX, AA_TO_IDX, PROTON, H2O
from src.utils.peptide_utils import process_peptide_with_modifications, UnsupportedModificationError


class MGFDataset(BaseMassSpecDataset, Dataset):
    """
    Dataset class for loading mass spectra from mzML and MGF files.

    Supports unified conversion across multiple modification formats, including:
    - ProForma: M[Oxidation], C[Carbamidomethyl]
    - Mass shift: M(+15.99), C(+57.02)
    - Shorthand: M(ox), C(carbamidomethyl)
    - Unimod: M[UNIMOD:35]

    Returned item fields:
        - spectrum: Fixed-length spectrum tensor padded to n_peaks
        - spectrum_mask: Boolean mask for invalid/padded peaks (True where m/z == 0)
        - precursor: Tensor of [precursor_mz, precursor_charge]
        - peptide_token: Tokenized peptide sequence (padded when modified_sequence is empty)
        - peptide_mask: Peptide attention mask
        - meta_info: Tuple of (experiment_name, modified_sequence)

    Notes:
        - Designed for de novo sequencing inference; does not include peak annotations (ion_types, neutral_loss, etc.).
        - Does not apply data augmentation.
        - Spectra are padded/truncated to n_peaks for consistency with SpectrumDataset.
        - Eagerly loads all spectra into memory during initialization with progress bars.
        - Supports multi-worker DataLoader (num_workers > 0).
        - Uses optimized pyteomics reader settings to minimize parsing overhead.
    """
    
    def __init__(
        self,
        data_paths: Union[str, List[str]],
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        # Accept either a single file path or a list of paths
        if isinstance(data_paths, str):
            data_paths = [data_paths]
        self.data_paths = self._collect_files(data_paths)
        
        # Eagerly load all spectra into memory
        self.spectra_data = []
        self._load_spectra()
    
    def _collect_files(self, paths: List[str]) -> List[str]:
        """Collect all supported files (.mzML and .mgf), traversing directories recursively."""
        file_list = []
        for path in paths:
            if os.path.isdir(path):
                for root, _, files in os.walk(path):
                    for f in files:
                        if f.lower().endswith(('.mzml', '.mgf')):
                            file_list.append(os.path.join(root, f))
            else:
                if path.lower().endswith(('.mzml', '.mgf')):
                    file_list.append(path)
        return sorted(file_list)
    
    def _load_spectra(self):
        """Load all spectra into memory using multi-threaded processing."""
        for file_path in tqdm(self.data_paths, desc="Loading spectrum files"):
            file_ext = Path(file_path).suffix.lower()
            try:
                if file_ext == '.mzml':
                    self._load_mzml(file_path)
                elif file_ext == '.mgf':
                    self._load_mgf(file_path)
            except ImportError:
                raise
            except Exception as e:
                print(f"Warning: failed to load file {file_path}: {e}")
                continue
    
    def _process_mzml_spectrum(self, spectrum: Dict, file_name: str, spectrum_counter: int) -> Dict:
        """Process a single mzML spectrum (extract arrays, sort by m/z, and parse metadata)."""
        # Extract m/z and intensity arrays
        mz_array = spectrum.get('m/z array', np.array([], dtype=np.float32))
        intensity_array = spectrum.get('intensity array', np.array([], dtype=np.float32))
        
        # Skip empty spectra
        if mz_array.size == 0 or intensity_array.size == 0:
            return None
        
        # Sort by m/z only if not already sorted
        if mz_array.size > 1 and np.any(mz_array[:-1] > mz_array[1:]):
            sort_indices = np.argsort(mz_array)
            mz_array = mz_array[sort_indices]
            intensity_array = intensity_array[sort_indices]
        
        # Extract precursor information
        precursor_list = spectrum.get('precursorList', {}).get('precursor', [])
        if not precursor_list:
            return None
        
        precursor = precursor_list[0]
        precursor_info = precursor.get('selectedIonList', {}).get('selectedIon', [{}])[0]
        precursor_mz = precursor_info.get('selected ion m/z', 0.0)
        precursor_charge = int(precursor_info.get('charge state', 1))
        
        if precursor_mz == 0.0:
            return None
        
        # Extract spectrum metadata
        peptide = self._extract_peptide_from_mzml(spectrum)
        activation_type = self._extract_activation_type(spectrum)
        scan_id = spectrum.get('id', '')
        scan_list = spectrum.get('scanList', {}).get('scan', [])
        rt = scan_list[0].get('scan start time', 0.0) if scan_list else 0.0
        
        return {
            'mz_array': mz_array,
            'intensity_array': intensity_array,
            'precursor_mz': precursor_mz,
            'precursor_charge': precursor_charge,
            'modified_sequence': peptide,
            'activation_type': activation_type,
            'scan_id': scan_id,
            'retention_time': rt,
            'mgf_source_stem': file_name,
            'experiment_name': f"{file_name}_{scan_id}",
            'spectrum_file_index': spectrum_counter,
        }
    
    def _load_mzml(self, file_path: str):
        """Load spectra from an mzML file."""
        try:
            reader = mzml.read(
                file_path, 
                read_schema=False,
                iterative=True,
                use_index=False,
                dtype={'m/z array': np.float32, 'intensity array': np.float32},
                decode_binary=True
            )
            file_name = Path(file_path).stem
            
            # Collect raw MS2 spectra
            raw_spectra = []
            spectrum_counter = 0
            error_count = 0
            
            with tqdm(desc=f"Reading {file_name}", unit="spectra", leave=False) as pbar:
                # Manually iterate to catch per-spectrum reader exceptions
                while True:
                    try:
                        spectrum = next(reader)
                        pbar.update(1)
                        raw_spectra.append((spectrum, spectrum_counter))
                        spectrum_counter += 1
                    except StopIteration:
                        # End of stream
                        break
                    except Exception as e:
                        # Skip malformed spectra and continue reading
                        error_count += 1
                        if error_count <= 5:  # Print details for the first 5 errors only
                            print(f"Warning: skipping spectrum #{spectrum_counter} (file: {file_name}): {e}")
                        spectrum_counter += 1
                        # Continue to the next spectrum
                        continue
            
            if error_count > 0:
                print(f"Warning: skipped {error_count} malformed spectra in file {file_name}")
            
            # Process spectra in parallel across threads
            if not raw_spectra:
                return
            
            max_workers = min(len(raw_spectra), os.cpu_count() or 4, 8)  # Cap maximum worker threads
            processed_spectra = []
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit processing tasks
                futures = [
                    executor.submit(self._process_mzml_spectrum, spectrum, file_name, counter)
                    for spectrum, counter in raw_spectra
                ]
                
                # Collect processed results
                with tqdm(total=len(futures), desc=f"Processing {file_name}", leave=False, unit="spectra") as pbar:
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                            if result is not None:
                                processed_spectra.append(result)
                        except Exception as e:
                            # Ignore errors encountered while processing individual spectra
                            pass
                        pbar.update(1)
            
            # Restore original file order
            processed_spectra.sort(key=lambda x: x['spectrum_file_index'])
            self.spectra_data.extend(processed_spectra)
            
        except Exception as e:
            if isinstance(e, ImportError) or "psims" in str(e).lower():
                raise ImportError(
                    f"Reading mzML file '{file_path}' requires the optional 'psims' package "
                    "(`pip install psims`). Verified input format is .mgf; convert .mzML to .mgf "
                    "or install psims."
                ) from e
            print(f"Error reading mzML file {file_path}: {e}")
    
    def _process_mgf_spectrum(self, spectrum: Dict, file_name: str, spectrum_counter: int) -> Dict:
        """Process a single MGF spectrum (extract arrays, sort by m/z, and parse metadata)."""
        # Extract m/z and intensity arrays
        mz_array = spectrum.get('m/z array', np.array([], dtype=np.float32))
        intensity_array = spectrum.get('intensity array', np.array([], dtype=np.float32))
        
        # Skip empty spectra
        if mz_array.size == 0 or intensity_array.size == 0:
            return None
        
        # Sort by m/z only if not already sorted
        if mz_array.size > 1 and np.any(mz_array[:-1] > mz_array[1:]):
            sort_indices = np.argsort(mz_array)
            mz_array = mz_array[sort_indices]
            intensity_array = intensity_array[sort_indices]
        
        # Extract precursor information
        params = spectrum.get('params', {})
        pepmass = params.get('pepmass', [0.0])
        charge = params.get('charge', [1])
        
        precursor_mz = float(pepmass[0] if isinstance(pepmass, (list, tuple)) else pepmass)
        precursor_charge = int(charge[0] if isinstance(charge, (list, tuple)) else charge)
        
        if precursor_mz == 0.0:
            return None
        
        def _param_str(*keys: str) -> str:
            for k in keys:
                v = params.get(k)
                if v is None:
                    continue
                if isinstance(v, (list, tuple)) and len(v) > 0:
                    v = v[0]
                s = str(v).strip()
                if s:
                    return s
            return ''

        # Spectrum identifier: prefer TITLE, then SCANS, falling back to file-internal index
        raw_title = _param_str('title', 'TITLE')
        scans_str = _param_str('scans', 'SCANS')
        spectrum_label = raw_title or scans_str or f"index_{spectrum_counter}"

        # TITLE is a spectrum identifier, not a reference sequence.
        # Unannotated spectra must retain an empty ground-truth field.
        peptide = _param_str('seq', 'SEQ')

        # Extract metadata
        activation_type = params.get('activation', 'UNK')
        scan_id = scans_str
        rt = params.get('rtinseconds', 0.0)
        
        return {
            'mz_array': mz_array,
            'intensity_array': intensity_array,
            'precursor_mz': precursor_mz,
            'precursor_charge': precursor_charge,
            'modified_sequence': peptide,
            'activation_type': activation_type,
            'scan_id': scan_id,
            'retention_time': rt,
            'mgf_source_stem': file_name,
            'experiment_name': f"{file_name}_{spectrum_label}",
            'spectrum_file_index': spectrum_counter,
        }
    
    def _load_mgf(self, file_path: str):
        """Load spectra from an MGF file."""
        try:
            file_name = Path(file_path).stem
            
            reader = mgf.read(
                file_path,
                convert_arrays=1,
                read_charges=False,
                read_ions=False,
                use_header=False,
                use_index=False,
                dtype=np.float32
            )
            
            # Collect raw spectra
            raw_spectra = []
            spectrum_counter = 0
            with tqdm(desc=f"Reading {file_name}", unit="spectra", leave=False) as pbar:
                for spectrum in reader:
                    pbar.update(1)
                    raw_spectra.append((spectrum, spectrum_counter))
                    spectrum_counter += 1
            
            # Process spectra in parallel across threads
            if not raw_spectra:
                return
            
            max_workers = min(len(raw_spectra), os.cpu_count() or 4, 8)  # Cap maximum worker threads
            processed_spectra = []
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit processing tasks
                futures = [
                    executor.submit(self._process_mgf_spectrum, spectrum, file_name, counter)
                    for spectrum, counter in raw_spectra
                ]
                
                # Collect processed results
                with tqdm(total=len(futures), desc=f"Processing {file_name}", leave=False, unit="spectra") as pbar:
                    for future in as_completed(futures):
                        result = future.result()
                        if result is not None:
                            processed_spectra.append(result)
                        pbar.update(1)
            
            # Restore original file order
            processed_spectra.sort(key=lambda x: x['spectrum_file_index'])
            self.spectra_data.extend(processed_spectra)
            
        except Exception as e:
            print(f"Error reading MGF file {file_path}: {e}")
    
    def _extract_peptide_from_mzml(self, spectrum: Dict) -> str:
        """Extract peptide sequence from an mzML spectrum dictionary."""
        # Check spectrum-level userParam entries
        user_params = spectrum.get('userParam', [])
        for param in user_params:
            if isinstance(param, dict):
                name = param.get('name', '').lower()
                value = param.get('value', '')
                if 'peptide' in name or 'sequence' in name:
                    return str(value)
        
        # Check scanList userParam entries
        scan_list = spectrum.get('scanList', {}).get('scan', [])
        for scan in scan_list:
            user_params = scan.get('userParam', [])
            for param in user_params:
                if isinstance(param, dict):
                    name = param.get('name', '').lower()
                    value = param.get('value', '')
                    if 'peptide' in name or 'sequence' in name:
                        return str(value)
        
        return ''
    
    def _extract_activation_type(self, spectrum: Dict) -> str:
        """Extract fragmentation activation type from an mzML spectrum."""
        # Extract activation method from precursor metadata
        precursor_list = spectrum.get('precursorList', {}).get('precursor', [])
        if precursor_list:
            precursor = precursor_list[0]
            activation = precursor.get('activation', {})
            method = activation.get('activation method', 'UNK')
            
            # Map to standardized activation type labels
            method_upper = method.upper()
            if 'HCD' in method_upper or 'HIGHCID' in method_upper:
                return 'HCD'
            elif 'CID' in method_upper or 'COLLISION' in method_upper:
                return 'CID'
            elif 'ETD' in method_upper:
                return 'ETD'
            elif 'ETCID' in method_upper:
                return 'ETCID'
            elif 'ETHCD' in method_upper:
                return 'ETHCD'
        
        return 'UNK'
    
    def _process_peptide(self, peptide: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tokenize a peptide sequence with standardized modification handling.
        Overrides the base class method to support multiple modification formats.
        """
        result = process_peptide_with_modifications(peptide, max_len=self.max_len, skip_unsupported=True)
        if result is None:
            # Return an empty padded sequence for unsupported modifications
            pep_tokens = [AA_TO_IDX['[PAD]']] * self.max_len
            mask = [False] * self.max_len
            return (
                torch.tensor(pep_tokens),
                torch.tensor(mask, dtype=torch.bool)
            )
        return result
    
    def __len__(self) -> int:
        """Return the number of spectra in the dataset."""
        return len(self.spectra_data)
    
    def __getitem__(self, idx: int) -> Dict:
        """Return a single processed spectrum sample."""
        if idx >= len(self.spectra_data):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.spectra_data)}")
        
        row = self.spectra_data[idx]

        mz_array = torch.nan_to_num(torch.tensor(row["mz_array"]), nan=0.0)
        int_array = torch.nan_to_num(torch.tensor(row["intensity_array"]), nan=0.0)
        
        # Tokenize peptide sequence (may be empty for unlabeled spectra)
        pep_tokens, pep_attention_mask = self._process_peptide(
            row.get("modified_sequence", "")
        )
        
        # Filter and pad spectrum peaks to n_peaks using the base class method
        spectrum, filtered_indices = self._process_peaks(
            mz_array, int_array, 
            row["precursor_mz"], 
            row["precursor_charge"]
        )
        
        # Boolean mask: True indicates invalid/padded peaks (m/z == 0)
        spectrum_mask = (spectrum[:, 0] == 0)
        
        # Compute neutral precursor mass
        precursor_mz = row["precursor_mz"]
        charge = row["precursor_charge"]
        neutral_mass = precursor_mz * charge - charge * PROTON - H2O
        
        # Retrieve peptide sequence
        peptide = row.get("modified_sequence", "")
        
        # Retrieve spectrum identifier (aligned with MGF TITLE/SCANS)
        spectrum_id = row.get('experiment_name', '')
        scan_id = row.get('scan_id', '')
        
        # Retrieve within-file spectrum index recorded during loading
        spectrum_file_index = row.get('spectrum_file_index', idx)
        
        return {
            'spectrum': spectrum,  # Fixed length n_peaks
            'spectrum_mask': spectrum_mask,
            'precursor': torch.tensor([row["precursor_mz"], row["precursor_charge"]], dtype=torch.float32),
            'peptide_token': pep_tokens,
            'peptide_mask': pep_attention_mask,
            'peptide': peptide,  # Consistent with SearchDataset
            'neutral_mass': neutral_mass,
            'file': spectrum_id,
            'mgf_source_stem': row.get('mgf_source_stem'),
            'spectrum_file_index': spectrum_file_index,  # Within-file spectrum index
            'meta_info': (spectrum_id, peptide)
        }