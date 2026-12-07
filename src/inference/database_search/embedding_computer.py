"""Embedding computation module for spectra and peptides."""
import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
from pathlib import Path
import tempfile


def compute_spectrum_embeddings(
    model,
    spectrum_loader: DataLoader,
    device: torch.device,
    use_fp16: bool = True,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Compute spectrum embedding vectors with optional FP16 mixed precision.

    Args:
        model: Encoding model.
        spectrum_loader: Spectrum DataLoader.
        device: Target computation device.
        use_fp16: Whether to use FP16 mixed precision on CUDA.

    Returns:
        embeddings: Normalized embedding matrix of shape (N, D) in float32.
        metadata: List of spectrum metadata dictionaries containing peptide,
            precursor_mz, charge, neutral_mass, file, and spectrum_file_index.
    """
    embeddings_list = []
    metadata_list = []
    
    # Check FP16 availability
    use_fp16 = use_fp16 and device.type == 'cuda' and torch.cuda.is_available()
    
    # Total batches for progress bar
    total_batches = len(spectrum_loader)
    
    with torch.no_grad():
        # Use autocast for FP16 mixed-precision inference
        autocast_context = torch.amp.autocast('cuda', enabled=use_fp16)
        
        for batch_idx, batch in enumerate(tqdm(spectrum_loader, desc="Computing spectrum embeddings", total=total_batches)):
            # Move batch tensors to device
            spectrum = batch['spectrum'].to(device, non_blocking=True)
            spectrum_mask = batch['spectrum_mask'].to(device, non_blocking=True)
            precursor = batch['precursor'].to(device, non_blocking=True)
            
            # Compute embeddings under mixed precision
            with autocast_context:
                _, _, _, spectrum_feat = model.encode_spectrum(spectrum, spectrum_mask, precursor)
            
            embeddings = spectrum_feat.detach().cpu().float().numpy()
            embeddings_list.append(embeddings)
            
            # Extract per-spectrum metadata
            batch_size = len(batch['peptide'])
            precursor_np = precursor.cpu().float().numpy()
            neutral_masses = batch['neutral_mass']
            
            if isinstance(neutral_masses, torch.Tensor):
                neutral_masses = neutral_masses.cpu().numpy()
            
            for i in range(batch_size):
                metadata_list.append({
                    'peptide': batch['peptide'][i],
                    'precursor_mz': float(precursor_np[i, 0]),
                    'charge': int(precursor_np[i, 1]),
                    'neutral_mass': float(neutral_masses[i] if hasattr(neutral_masses[i], 'item') else neutral_masses[i]),
                    'file': batch.get('file', [''] * batch_size)[i] if isinstance(batch.get('file'), list) else batch.get('file', ''),
                    'spectrum_file_index': _get_spectrum_file_index(batch, i),
                })
    
    # Concatenate all batch embeddings
    embeddings = np.vstack(embeddings_list).astype(np.float32)
    
    return embeddings, metadata_list


def compute_peptide_embeddings(
    model,
    batch: Dict,
    device: torch.device,
    use_fp16: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    Compute peptide embedding vectors for a single batch in streaming mode.

    Args:
        model: Encoding model.
        batch: Single batch dictionary from a peptide DataLoader.
        device: Target computation device.
        use_fp16: Whether to use FP16 mixed precision on CUDA.

    Returns:
        embeddings: Batch embedding matrix of shape (batch_size, D) in float16 (if use_fp16) or float32.
        metadata: Batch metadata dictionary containing 'peptides', 'decoys', and 'masses' lists.
    """
    # Check FP16 availability
    use_fp16 = use_fp16 and device.type == 'cuda' and torch.cuda.is_available()
    
    with torch.no_grad():
        # Move batch tensors to device
        peptide_token = batch['peptide_token'].to(device, non_blocking=True)
        peptide_mask = batch['peptide_mask'].to(device, non_blocking=True)
        
        # Compute embeddings under mixed precision
        autocast_context = torch.amp.autocast('cuda', enabled=use_fp16)
        with autocast_context:
            _, pep_feat = model.encode_peptide(peptide_token, peptide_mask)
        
        # Move to CPU, retaining FP16 when enabled to halve memory usage
        if use_fp16:
            embeddings = pep_feat.detach().cpu().half().numpy()  # FP16: halves memory footprint
        else:
            embeddings = pep_feat.detach().cpu().float().numpy()  # FP32
    
    # Collect batch metadata
    batch_peptides = batch['peptide']
    decoy_batch = batch['decoy']
    if isinstance(decoy_batch, torch.Tensor):
        decoys = decoy_batch.cpu().tolist()
    else:
        decoys = [bool(d) for d in decoy_batch]
    
    pep_masses = batch['pep_mass']
    if isinstance(pep_masses, torch.Tensor):
        masses = pep_masses.cpu().numpy().tolist()
    else:
        masses = [float(m) for m in pep_masses]
    
    metadata = {
        'peptides': batch_peptides,
        'decoys': decoys,
        'masses': masses,
    }
    
    return embeddings, metadata

def _get_spectrum_file_index(batch: Dict, idx: int) -> int:
    """Extract the spectrum file index for sample ``idx`` in a batch."""
    file_index_batch = batch.get('spectrum_file_index')
    if file_index_batch is None:
        return idx
    
    if isinstance(file_index_batch, torch.Tensor):
        return int(file_index_batch[idx].item())
    elif isinstance(file_index_batch, (list, tuple)):
        return int(file_index_batch[idx])
    else:
        return int(file_index_batch)

