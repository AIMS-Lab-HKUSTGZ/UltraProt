"""Core inference module for tandem mass spectrum simulation."""
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from torch.utils.data import DataLoader
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from src.utils.constants import IDX_TO_ACT
from src.utils.annotation_utils import enumerate_theoretical_by_ions, parse_peptide


def _expand_to_fixed_length(
    values: list,
    pep_len: int,
    target_len: int,
    max_by_charge: int,
    loss_types: list,
    pad_value: float,
) -> list:
    """
    Pad theoretical fragment-ion values to a fixed length matching the training layout.

    Args:
        values: Raw theoretical ion value array.
        pep_len: Actual peptide length excluding N-terminal modifications.
        target_len: Target padded length (max_len).
        max_by_charge: Maximum fragment ion charge state.
        loss_types: List of neutral loss types.
        pad_value: Value used for padding.

    Returns:
        Fixed-length padded list of theoretical ion values.
    """
    if pep_len <= 1:
        return []
    target_len = max(target_len, pep_len)
    src_block = 2 * (pep_len - 1)
    dst_block = 2 * (target_len - 1)
    blocks = max_by_charge * (len(loss_types) + 1)
    total_len = blocks * dst_block
    if src_block == 0 or dst_block == 0:
        return []
    if len(values) < blocks * src_block:
        values = list(values) + [pad_value] * (blocks * src_block - len(values))
    result = [pad_value] * total_len
    for b in range(blocks):
        src_start = b * src_block
        src_mid = src_start + (pep_len - 1)
        src_end = src_start + src_block
        dst_start = b * dst_block
        dst_mid = dst_start + (target_len - 1)
        result[dst_start:dst_start + (pep_len - 1)] = values[src_start:src_mid]
        result[dst_mid:dst_mid + (pep_len - 1)] = values[src_mid:src_end]
    return result


def _peptide_length_no_nterm(peptide: str) -> int:
    """Compute peptide length excluding N-terminal modifications."""
    if not peptide:
        return 0
    try:
        parsed = parse_peptide(peptide)
        if parsed and str(parsed[0][0]).startswith("("):
            return max(0, len(parsed) - 1)
        return len(parsed)
    except Exception:
        return 0


def _fix_nterm_theo_order(
    theo_mz: list,
    pep_len_no_nterm: int,
    pep_len_raw: int,
    max_by_charge: int,
    loss_types: list,
) -> list:
    """
    Adjust theoretical m/z ordering for peptides with N-terminal modifications
    to remain consistent with training.
    """
    if pep_len_no_nterm <= 1 or pep_len_raw <= pep_len_no_nterm:
        return theo_mz
    raw_block = 2 * (pep_len_raw - 1)
    fixed_block = 2 * (pep_len_no_nterm - 1)
    blocks = max_by_charge * (len(loss_types) + 1)
    needed_len = blocks * raw_block
    if len(theo_mz) < needed_len:
        return theo_mz
    fixed = []
    for b in range(blocks):
        start = b * raw_block
        mid = start + (pep_len_raw - 1)
        end = start + raw_block
        b_list = theo_mz[start:mid]
        y_list = theo_mz[mid:end]
        if len(b_list) < (pep_len_raw - 1) or len(y_list) < (pep_len_raw - 1):
            continue
        b_list = b_list[1:]  # drop n-term-only b1
        y_list = y_list[:-1]  # drop y at n-term position
        if len(b_list) != (pep_len_no_nterm - 1) or len(y_list) != (pep_len_no_nterm - 1):
            continue
        fixed.extend(b_list)
        fixed.extend(y_list)
    if len(fixed) != blocks * fixed_block:
        return theo_mz
    return fixed


def _process_single_peptide(args):
    """
    Match predicted intensities with theoretical ions for a single peptide.
    Must remain a top-level function so it can be pickled by multiprocessing.

    Returns:
        (index, (mz_array, intensity_array))
    """
    idx, peptide, charge, intensities, max_len, max_by_charge, neutral_loss_types, threshold = args
    
    try:
        # Early return if the peptide or intensity array is empty
        if not peptide or len(intensities) == 0:
            return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        
        # Parse the peptide once to avoid redundant calls
        parsed = parse_peptide(peptide)
        if not parsed or len(parsed) <= 1:
            return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        
        pep_len_raw = len(parsed)
        has_nterm = str(parsed[0][0]).startswith("(")
        pep_len_no_nterm = max(0, pep_len_raw - 1) if has_nterm else pep_len_raw
        
        # Enumerate theoretical b/y fragment ion m/z values
        theo_result = enumerate_theoretical_by_ions(
            peptide=peptide,
            max_charge=max_by_charge,
            neutral_loss_types=neutral_loss_types,
        )
        theo_mz = theo_result.get("theo_mz_array", [])
        
        if not theo_mz:
            return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        
        # Adjust ordering when an N-terminal modification is present
        if has_nterm and pep_len_no_nterm > 0:
            theo_mz = _fix_nterm_theo_order(
                theo_mz,
                pep_len_no_nterm=pep_len_no_nterm,
                pep_len_raw=pep_len_raw,
                max_by_charge=max_by_charge,
                loss_types=neutral_loss_types,
            )
        
        # Pad to fixed length
        pep_len = pep_len_no_nterm if pep_len_no_nterm > 0 else pep_len_raw
        theo_mz_expanded = _expand_to_fixed_length(
            theo_mz,
            pep_len=pep_len,
            target_len=max_len,
            max_by_charge=max_by_charge,
            loss_types=neutral_loss_types,
            pad_value=0.0,
        )
        
        if not theo_mz_expanded:
            return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        
        # Align lengths and convert to NumPy arrays for vectorized operations
        min_len = min(len(theo_mz_expanded), len(intensities))
        theo_mz_array = np.array(theo_mz_expanded[:min_len], dtype=np.float32)
        intensity_array = np.array(intensities[:min_len], dtype=np.float32)
        
        # Retain only ions with intensity above threshold and m/z > 0
        valid_mask = (intensity_array > threshold) & (theo_mz_array > 0)
        
        if not np.any(valid_mask):
            return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        
        # Extract valid peaks and sort by m/z
        mz_array = theo_mz_array[valid_mask]
        intensity_array_filtered = intensity_array[valid_mask]
        sort_indices = np.argsort(mz_array)
        mz_array_sorted = mz_array[sort_indices]
        intensity_array_sorted = intensity_array_filtered[sort_indices]
        
        # Merge duplicate m/z values by keeping the maximum intensity
        if len(mz_array_sorted) > 0:
            # Round m/z values to handle floating-point precision when deduplicating
            unique_mz = []
            unique_intensity = []
            
            # Aggregate intensities per rounded m/z key (keeping maximum)
            mz_intensity_dict = {}
            for mz, intensity in zip(mz_array_sorted, intensity_array_sorted):
                # Round to 6 decimal places to match MGF output precision
                mz_rounded = round(float(mz), 6)
                if mz_rounded not in mz_intensity_dict:
                    mz_intensity_dict[mz_rounded] = intensity
                else:
                    # Keep the maximum intensity
                    mz_intensity_dict[mz_rounded] = max(mz_intensity_dict[mz_rounded], intensity)
            
            # Convert back to arrays and sort by m/z
            unique_mz = np.array(list(mz_intensity_dict.keys()), dtype=np.float32)
            unique_intensity = np.array([mz_intensity_dict[mz] for mz in unique_mz], dtype=np.float32)
            sort_indices = np.argsort(unique_mz)
            
            return (idx, (unique_mz[sort_indices], unique_intensity[sort_indices]))
        else:
            return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
            
    except Exception:
        # Silently fall back to empty peak arrays on parsing/computation error
        return (idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))


def _precompute_theoretical_ions(peptide: str, max_len: int, max_by_charge: int, neutral_loss_types: List[str]) -> Optional[np.ndarray]:
    """
    Precompute the fixed-length padded theoretical m/z array for a single peptide.

    Returns:
        Padded theoretical m/z array, or None if computation fails.
    """
    try:
        if not peptide:
            return None
        
        # Parse peptide sequence
        parsed = parse_peptide(peptide)
        if not parsed or len(parsed) <= 1:
            return None
        
        pep_len_raw = len(parsed)
        has_nterm = str(parsed[0][0]).startswith("(")
        pep_len_no_nterm = max(0, pep_len_raw - 1) if has_nterm else pep_len_raw
        
        # Enumerate theoretical b/y fragment ion m/z values
        theo_result = enumerate_theoretical_by_ions(
            peptide=peptide,
            max_charge=max_by_charge,
            neutral_loss_types=neutral_loss_types,
        )
        theo_mz = theo_result.get("theo_mz_array", [])
        
        if not theo_mz:
            return None
        
        # Adjust ordering when an N-terminal modification is present
        if has_nterm and pep_len_no_nterm > 0:
            theo_mz = _fix_nterm_theo_order(
                theo_mz,
                pep_len_no_nterm=pep_len_no_nterm,
                pep_len_raw=pep_len_raw,
                max_by_charge=max_by_charge,
                loss_types=neutral_loss_types,
            )
        
        # Pad to fixed length
        pep_len = pep_len_no_nterm if pep_len_no_nterm > 0 else pep_len_raw
        theo_mz_expanded = _expand_to_fixed_length(
            theo_mz,
            pep_len=pep_len,
            target_len=max_len,
            max_by_charge=max_by_charge,
            loss_types=neutral_loss_types,
            pad_value=0.0,
        )
        
        if not theo_mz_expanded:
            return None
        
        return np.array(theo_mz_expanded, dtype=np.float32)
    except Exception:
        return None


def _precompute_batch_theoretical_ions(args):
    """
    Precompute theoretical m/z arrays for a batch of peptides (for multiprocessing).

    Args:
        args: (peptide_batch, max_len, max_by_charge, neutral_loss_types)

    Returns:
        Dict[str, np.ndarray]: Mapping from peptide sequence to theoretical m/z array.
    """
    peptide_batch, max_len, max_by_charge, neutral_loss_types = args
    result = {}
    for peptide in peptide_batch:
        theo_mz = _precompute_theoretical_ions(peptide, max_len, max_by_charge, neutral_loss_types)
        if theo_mz is not None:
            result[peptide] = theo_mz
    return result


def _process_batch_samples(args):
    """
    Process a batch of samples using multiprocessing (module-level for pickling).

    Args:
        args: (batch_indices, batch_peptides, batch_intensities, theo_mz_cache,
               max_len, max_by_charge, neutral_loss_types, threshold)

    Returns:
        List of (idx, (mz_array, intensity_array)) tuples.
    """
    batch_indices, batch_peptides, batch_intensities, theo_mz_cache, max_len, max_by_charge, neutral_loss_types, threshold = args
    batch_results = []
    for idx, peptide, intensities in zip(batch_indices, batch_peptides, batch_intensities):
        try:
            mz_array, intensity_array = _process_single_sample(
                peptide,
                intensities,
                theo_mz_cache,
                max_len,
                max_by_charge,
                neutral_loss_types,
                threshold,
            )
            batch_results.append((idx, (mz_array, intensity_array)))
        except Exception:
            # Fall back to empty arrays if sample processing fails
            batch_results.append((idx, (np.array([], dtype=np.float32), np.array([], dtype=np.float32))))
    return batch_results


def _process_single_sample(
    peptide: str,
    intensities: np.ndarray,
    theo_mz_cache: Dict[str, np.ndarray],
    max_len: int,
    max_by_charge: int,
    neutral_loss_types: List[str],
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match theoretical ions for a single sample using the precomputed lookup table.

    Returns:
        (mz_array, intensity_array)
    """
    if not peptide or len(intensities) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    
    # Retrieve theoretical m/z array from cache
    theo_mz_expanded = theo_mz_cache.get(peptide)
    if theo_mz_expanded is None:
        # Compute and cache on miss
        theo_mz_expanded = _precompute_theoretical_ions(peptide, max_len, max_by_charge, neutral_loss_types)
        if theo_mz_expanded is None:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        theo_mz_cache[peptide] = theo_mz_expanded
    
    # Align lengths
    min_len = min(len(theo_mz_expanded), len(intensities))
    theo_mz_array = theo_mz_expanded[:min_len]
    intensity_array = np.array(intensities[:min_len], dtype=np.float32)
    
    # Retain only ions with intensity above threshold and m/z > 0
    valid_mask = (intensity_array > threshold) & (theo_mz_array > 0)
    if not np.any(valid_mask):
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    
    # Extract valid peaks and sort by m/z
    mz_array = theo_mz_array[valid_mask]
    intensity_array_filtered = intensity_array[valid_mask]
    sort_indices = np.argsort(mz_array)
    mz_array_sorted = mz_array[sort_indices]
    intensity_array_sorted = intensity_array_filtered[sort_indices]
    
    # Merge duplicate m/z values by keeping the maximum intensity
    mz_intensity_dict = {}
    for mz, intensity in zip(mz_array_sorted, intensity_array_sorted):
        mz_rounded = round(float(mz), 6)
        if mz_rounded not in mz_intensity_dict:
            mz_intensity_dict[mz_rounded] = intensity
        else:
            mz_intensity_dict[mz_rounded] = max(mz_intensity_dict[mz_rounded], intensity)
    
    # Convert back to sorted arrays using dictionary keys directly to avoid KeyError
    unique_mz_list = sorted(mz_intensity_dict.keys())
    unique_intensity_list = [mz_intensity_dict[mz] for mz in unique_mz_list]
    
    return np.array(unique_mz_list, dtype=np.float32), np.array(unique_intensity_list, dtype=np.float32)


def intensity_predictions_to_theoretical_peaks(
    intensity_predictions: torch.Tensor,
    peptides: List[str],
    charges: List[int],
    max_len: int,
    max_by_charge: int,
    neutral_loss_types: List[str],
    threshold: float = 0.01,
    num_workers: Optional[int] = None,
    batch_size_precompute: int = 1000,
    batch_size_process: int = 10000,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Convert predicted fragment-ion intensities into (m/z, intensity) peak pairs
    using a precomputed lookup table.

    Optimization strategy:
    1. Deduplicate peptides to collect unique sequences.
    2. Precompute theoretical ion m/z arrays in parallel batches across processes
       to minimize IPC overhead.
    3. Match and filter peaks across all samples in parallel using the lookup table.

    Args:
        intensity_predictions: Predicted intensity tensor of shape [batch_size, by_vector_dim].
        peptides: List of peptide sequences.
        charges: List of precursor charge states (unused; kept for API compatibility).
        max_len: Maximum peptide length.
        max_by_charge: Maximum fragment ion charge state.
        neutral_loss_types: List of neutral loss types.
        threshold: Minimum predicted intensity threshold to retain a peak.
        num_workers: Number of worker processes (defaults to CPU core count if None).
        batch_size_precompute: Number of unique peptides per precomputation batch.
        batch_size_process: Number of samples per processing batch.

    Returns:
        List of (mz_array, intensity_array) tuples for each sample.
    """
    total_size = intensity_predictions.shape[0]
    intensities_np = intensity_predictions.cpu().numpy()
    
    # Step 1: Collect unique peptide sequences
    print("Step 1: Collecting unique peptides...")
    unique_peptides = list(set(peptides))
    print(f"  Unique peptides: {len(unique_peptides)} (total samples: {total_size})")
    
    # Step 2: Precompute theoretical ions in parallel (CPU-bound)
    if num_workers is None:
        num_workers = mp.cpu_count()
    print(f"Step 2: Precomputing theoretical ions in parallel ({num_workers} processes, batch size: {batch_size_precompute})...")
    
    # Split unique peptides into batches
    num_batches_precompute = (len(unique_peptides) + batch_size_precompute - 1) // batch_size_precompute
    peptide_batches = [
        unique_peptides[i * batch_size_precompute:(i + 1) * batch_size_precompute]
        for i in range(num_batches_precompute)
    ]
    
    theo_mz_cache = {}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit batched precomputation tasks
        future_to_batch = {
            executor.submit(_precompute_batch_theoretical_ions, (batch, max_len, max_by_charge, neutral_loss_types)): i
            for i, batch in enumerate(peptide_batches)
        }
        
        # Collect results and populate the lookup table
        for future in tqdm(as_completed(future_to_batch), total=len(peptide_batches), desc="Precomputing theoretical ions"):
            try:
                batch_result = future.result()
                theo_mz_cache.update(batch_result)
            except Exception as e:
                batch_idx = future_to_batch[future]
                print(f"Warning: Failed to compute theoretical ions for batch {batch_idx}: {e}")
                continue
    
    print(f"  Precomputation complete: computed theoretical ions for {len(theo_mz_cache)} peptides")
    
    # Step 3: Process all samples in parallel using the lookup table (CPU-bound)
    print(f"Step 3: Processing samples with lookup table ({num_workers} processes, batch size: {batch_size_process})...")
    
    # Partition samples into batches and pass theo_mz_cache to each worker
    num_batches_process = (total_size + batch_size_process - 1) // batch_size_process
    sample_batches = [
        (
            list(range(i * batch_size_process, min((i + 1) * batch_size_process, total_size))),
            [peptides[j] for j in range(i * batch_size_process, min((i + 1) * batch_size_process, total_size))],
            [intensities_np[j] for j in range(i * batch_size_process, min((i + 1) * batch_size_process, total_size))],
            theo_mz_cache,  # Shared theoretical m/z lookup table
            max_len,
            max_by_charge,
            neutral_loss_types,
            threshold,
        )
        for i in range(num_batches_process)
    ]
    
    peaks_list = [None] * total_size
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all batch jobs using the module-level worker function
        futures = {
            executor.submit(_process_batch_samples, batch): i
            for i, batch in enumerate(sample_batches)
        }
        
        # Collect results as batches finish
        for future in tqdm(as_completed(futures), total=len(sample_batches), desc="Processing theoretical ions"):
            try:
                batch_results = future.result()
                for idx, peaks in batch_results:
                    peaks_list[idx] = peaks
            except Exception as e:
                batch_idx = futures[future]
                print(f"Warning: Failed to process samples for batch {batch_idx}: {e}")
                # Populate failed batch entries with empty arrays
                batch = sample_batches[batch_idx]
                for idx in batch[0]:
                    if peaks_list[idx] is None:
                        peaks_list[idx] = (np.array([], dtype=np.float32), np.array([], dtype=np.float32))
                continue
    
    # Ensure every entry is populated (handle any remaining None values)
    for i in range(total_size):
        if peaks_list[i] is None:
            peaks_list[i] = (np.array([], dtype=np.float32), np.array([], dtype=np.float32))
    
    return peaks_list




def simulate_spectra(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.01,
    max_len: Optional[int] = None,
    max_by_charge: Optional[int] = None,
    neutral_loss_types: Optional[List[str]] = None,
    num_workers: Optional[int] = None,
) -> List[dict]:
    """
    Simulate tandem mass spectra in batches (predicting theoretical fragment ions).

    Optimization strategy:
    1. Stage 1: Run batched GPU inference to maximize GPU utilization.
    2. Stage 2: Deduplicate peptides, precompute theoretical ions across CPU
       processes, and match predicted intensities using the lookup table.

    Args:
        model: Spectrum simulation model.
        dataloader: Input DataLoader.
        device: Computation device.
        threshold: Minimum predicted intensity threshold to retain a peak.
        max_len: Maximum peptide length.
        max_by_charge: Maximum fragment ion charge state.
        neutral_loss_types: List of neutral loss types (exclude "None", which is
            added automatically by annotation_utils).
        num_workers: Number of worker processes for ion matching (defaults to CPU count).

    Returns:
        List of result dicts, each containing scan_id, peptide, precursor_mz,
        charge, act_type_idx, mz_array, and intensity_array.
    """
    # Infer defaults from model attributes when not explicitly provided
    if hasattr(model, 'max_len') and max_len is None:
        max_len = model.max_len
    if hasattr(model, 'max_by_charge') and max_by_charge is None:
        max_by_charge = model.max_by_charge
    if hasattr(model, 'neutral_loss_types') and neutral_loss_types is None:
        neutral_loss_types = model.neutral_loss_types
    
    if max_len is None or max_by_charge is None:
        raise ValueError("Both max_len and max_by_charge must be provided.")
    if neutral_loss_types is None:
        neutral_loss_types = ["H2O", "NH3"]
     
    # Stage 1: Batched GPU inference to collect predictions and metadata
    all_intensity_predictions = []
    all_metadata = []
    total_batches = len(dataloader)
    
    print("Stage 1: Running batched GPU inference...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference", total=total_batches):
            # Move inputs to device
            peptide_token = batch["peptide_token"].to(device, non_blocking=True)
            peptide_mask = batch["peptide_mask"].to(device, non_blocking=True)
            precursor = batch["precursor"].to(device, non_blocking=True)
            act_type = batch["act_type"].to(device, non_blocking=True)
            # NCE field (defaults to 0.25 if absent from batch)
            nce = batch.get("nce", torch.tensor(0.25))
            if isinstance(nce, torch.Tensor):
                nce = nce.to(device, non_blocking=True)
            else:
                nce = torch.tensor(nce, device=device)
            
            # Forward pass on GPU
            outputs = model(
                peptide_token=peptide_token,
                peptide_mask=peptide_mask,
                precursor=precursor,
                act_type=act_type,
                nce=nce,
            )
            intensity_predictions = outputs["intensity_predictions"]
            
            # Immediately move predictions to CPU to free GPU memory
            intensity_predictions_cpu = intensity_predictions.cpu()
            
            # Extract sample metadata
            batch_size = peptide_token.shape[0]
            precursor_np = precursor.cpu().float().numpy()
            act_type_np = act_type.cpu().long().numpy()
            peptides = batch["peptide"]
            charges = [int(precursor_np[i, 1]) for i in range(batch_size)]
            
            # Store predictions and metadata
            all_intensity_predictions.append(intensity_predictions_cpu)
            for i in range(batch_size):
                # Extract scan_id if present in the batch
                scan_id = ""
                if "scan_id" in batch:
                    scan_id_list = batch["scan_id"]
                    if isinstance(scan_id_list, (list, tuple)) and len(scan_id_list) > i:
                        scan_id = scan_id_list[i]
                    elif isinstance(scan_id_list, str):
                        scan_id = scan_id_list
                
                all_metadata.append({
                    "scan_id": scan_id,
                    "peptide": peptides[i],
                    "precursor_mz": float(precursor_np[i, 0]),
                    "charge": int(precursor_np[i, 1]),
                    "act_type_idx": int(act_type_np[i]),
                })
    
    # Stage 2: Match theoretical ions in parallel on CPU
    print(f"\nStage 2: Matching theoretical ions ({len(all_metadata)} samples)...")
    
    if len(all_metadata) == 0:
        print("Warning: No metadata found.")
        return []
    
    all_peptides = [meta["peptide"] for meta in all_metadata]
    all_charges = [meta["charge"] for meta in all_metadata]
    
    # Concatenate all predicted intensity tensors
    if len(all_intensity_predictions) > 0:
        print(f"Concatenating predictions from {len(all_intensity_predictions)} batches...")
        try:
            all_intensity_tensor = torch.cat(all_intensity_predictions, dim=0)
            print(f"Concatenation complete: total samples={all_intensity_tensor.shape[0]}, feature_dim={all_intensity_tensor.shape[1]}")
        except Exception as e:
            print(f"Error: Failed to concatenate predictions: {e}")
            import traceback
            traceback.print_exc()
            return []
        
    else:
        print("Warning: No predictions found.")
        return []
    
    # Convert predicted intensities to theoretical peaks via precomputed lookup table
    peaks_list = intensity_predictions_to_theoretical_peaks(
        intensity_predictions=all_intensity_tensor,
        peptides=all_peptides,
        charges=all_charges,
        max_len=max_len,
        max_by_charge=max_by_charge,
        neutral_loss_types=neutral_loss_types,
        threshold=threshold,
        num_workers=num_workers,
    )
    
    print("Assembling final results...")
    
    # Assemble final results (ensuring peaks are never None)
    results = []
    for meta, peaks in zip(all_metadata, peaks_list):
        if peaks is None:
            # Fall back to empty peak arrays if peaks is None
            mz_array = np.array([], dtype=np.float32)
            intensity_array = np.array([], dtype=np.float32)
        else:
            mz_array, intensity_array = peaks
        
        results.append({
            "scan_id": meta["scan_id"],
            "peptide": meta["peptide"],
            "precursor_mz": meta["precursor_mz"],
            "charge": meta["charge"],
            "act_type_idx": meta["act_type_idx"],
            "mz_array": mz_array,
            "intensity_array": intensity_array,
        })
    
    return results


def write_mgf_spectrum(
    f,
    peptide: str,
    precursor_mz: float,
    charge: int,
    act_type: str,
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    scan_id: str = ""
):
    """
    Write a single spectrum entry in MGF format.

    Combines input metadata (peptide, precursor_mz, charge, activation, scan_id)
    with model-predicted m/z and intensity arrays.

    Args:
        f: Open writable file object.
        peptide: Peptide sequence.
        precursor_mz: Precursor m/z value.
        charge: Precursor charge state.
        act_type: Fragmentation activation type.
        mz_array: Predicted fragment m/z array.
        intensity_array: Predicted intensity array (automatically normalized to [0, 1]).
        scan_id: Scan identifier.
    """
    # Normalize intensities to [0, 1]
    if len(intensity_array) > 0:
        max_intensity = np.max(intensity_array)
        if max_intensity > 0:
            intensity_array = intensity_array / max_intensity
    
    f.write("BEGIN IONS\n")
    f.write(f"PEPMASS={precursor_mz:.6f}\n")
    f.write(f"CHARGE={charge:+.0f}\n")
    if peptide:
        f.write(f"SEQ={peptide}\n")
    if act_type and act_type != "UNK":
        f.write(f"ACTIVATION={act_type}\n")
    if scan_id:
        f.write(f"TITLE={scan_id}\n")
    for mz, intensity in zip(mz_array, intensity_array):
        f.write(f"{mz:.6f} {intensity:.6f}\n")
    f.write("END IONS\n\n")


def save_results_to_mgf(
    results: list,
    output_path: Path,
    id_prefix: str = "scan"
):
    """
    Save simulated spectrum results to an MGF file.

    Args:
        results: List of simulated spectrum dictionaries.
        output_path: Destination MGF file path.
        id_prefix: Prefix for auto-generated scan IDs when scan_id is absent.
    """

    
    with open(output_path, "w", encoding="utf-8") as f:
        for scan_idx, result in enumerate(results):
            act_type_str = IDX_TO_ACT.get(result["act_type_idx"], "UNK")
            # Use original scan_id if available; otherwise generate one
            scan_id = result.get("scan_id", "")
            if not scan_id:
                scan_id = f"{id_prefix}_{scan_idx}"
            write_mgf_spectrum(
                f,
                result["peptide"],
                result["precursor_mz"],
                result["charge"],
                act_type_str,
                result["mz_array"],
                result["intensity_array"],
                scan_id,
            )


def compute_backbone_by_coordinates(
    peptide: str,
    max_len: int = 50,
    max_by_charge: int = 3,
    precursor_charge: Optional[int] = None,
    cysteine_mode: str = "carbamidomethyl",
) -> np.ndarray:
    """Compute theoretical backbone b/y m/z coordinates for fragment-intensity scoring."""
    import re
    proton = 1.007276467
    water = 18.0105647
    aa_masses = {
        "A": 71.037114, "C": 103.009185, "D": 115.026943, "E": 129.042593,
        "F": 147.068414, "G": 57.021464, "H": 137.058912, "I": 113.084064,
        "K": 128.094963, "L": 113.084064, "M": 131.040485, "N": 114.042927,
        "P": 97.052764, "Q": 128.058578, "R": 156.101111, "S": 87.032028,
        "T": 101.047670, "V": 99.068414, "W": 186.079313, "Y": 163.063329,
    }
    nterm_mods = {"(acetyl)": 42.010565, "(carbamyl)": 43.005814, "(-nh3)": -17.026549}
    res_mods = {"carbamidomethyl": 57.021464, "ox": 15.994915, "deamide": 0.984016, "phos": 79.966331}

    seq = re.sub(r"C\[\+57\.02146\d*\]", "C(carbamidomethyl)", peptide)
    seq = re.sub(r"M\[\+15\.99491\d*\]", "M(ox)", seq)
    shift = 0.0
    while seq.startswith("("):
        tok = next((m for m in nterm_mods if seq.startswith(m)), None)
        if tok is None:
            raise ValueError(f"Unsupported N-terminal modification in peptide: {peptide}")
        shift += nterm_mods[tok]
        seq = seq[len(tok):]

    masses = []
    pos = 0
    for m in re.finditer(r"([A-Z])(?:\(([^)]*)\)|\[([+-]?\d+(?:\.\d+)?)\])?", seq):
        if m.start() != pos or m.group(1) not in aa_masses:
            raise ValueError(f"Unsupported residue in peptide: {peptide}")
        val = aa_masses[m.group(1)]
        if m.group(2):
            if m.group(2) not in res_mods:
                raise ValueError(f"Unsupported modification '{m.group(2)}' in peptide: {peptide}")
            val += res_mods[m.group(2)]
        elif m.group(3):
            val += float(m.group(3))
        elif m.group(1) == "C" and cysteine_mode == "carbamidomethyl":
            val += 57.021464
        masses.append(val)
        pos = m.end()
    if pos != len(seq) or len(masses) < 2:
        raise ValueError(f"Incomplete peptide parse: {peptide}")
    masses[0] += shift

    slots = max_len - 1
    out = np.zeros(max_by_charge * 3 * 2 * slots, dtype=np.float64)
    prefix = np.cumsum(masses)[:-1]
    total = float(sum(masses))
    n_pos = min(len(prefix), slots)
    b_neutral = prefix[:n_pos]
    y_neutral = (total - prefix + water)[::-1][:n_pos]

    top_charge = max_by_charge if precursor_charge is None else min(max_by_charge, int(precursor_charge))
    for ch in range(1, top_charge + 1):
        base = (ch - 1) * 6
        out[base * slots : base * slots + n_pos] = (b_neutral + ch * proton) / ch
        out[(base + 1) * slots : (base + 1) * slots + n_pos] = (y_neutral + ch * proton) / ch
    return out
