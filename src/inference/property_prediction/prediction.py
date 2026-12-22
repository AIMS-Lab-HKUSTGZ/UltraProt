"""Core property prediction inference module (model forward pass only; excludes iRT-to-RT calibration and evaluation)."""
import torch
import numpy as np
from typing import List, Dict
from torch.utils.data import DataLoader
from tqdm import tqdm


def predict_properties(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    task: str = 'rt',  # 'rt' or 'ccs'
    norm_mean: float = 0.0,  # Normalization mean (default: 0.0)
    norm_std: float = 1.0,  # Normalization standard deviation (default: 1.0)
) -> List[dict]:
    """Run batched peptide property prediction.

    Args:
        model: Property prediction model.
        dataloader: Input DataLoader.
        device: Target computation device.
        task: Prediction task, either 'rt' or 'ccs'.
        norm_mean: Normalization mean used to invert scaling (default: 0.0).
        norm_std: Normalization standard deviation used to invert scaling (default: 1.0).

    Returns:
        List of prediction dictionaries containing peptide metadata and both normalized
        and denormalized predictions for the specified task.
    """
    assert task in ['rt', 'ccs'], f"task must be 'rt' or 'ccs', got '{task}'"
    
    results: List[Dict] = []
    total_batches = len(dataloader)
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting properties", total=total_batches):
            # Move inputs to device
            peptide_token = batch["peptide_token"].to(device, non_blocking=True)
            peptide_mask = batch["peptide_mask"].to(device, non_blocking=True)
            
            # Prepare model inputs
            model_kwargs = {
                'peptide_token': peptide_token,
                'peptide_mask': peptide_mask,
            }
            if task == 'ccs':
                model_kwargs['charge'] = batch['charge'].to(device, non_blocking=True)
            
            # Run inference
            outputs = model(**model_kwargs)
            property_pred_normalized = outputs["property_pred"].cpu().numpy()
            
            # Extract ground-truth targets
            batch_size = peptide_token.shape[0]
            if task == 'rt':
                property_true_normalized = batch["irt_normalized"].cpu().numpy()
                property_true = batch["retention_time"].cpu().numpy()
            else:
                property_true_normalized = batch["ccs_normalized"].cpu().numpy()
                property_true = batch["ccs"].cpu().numpy()
            
            # Invert normalization for predicted values
            property_pred = property_pred_normalized * norm_std + norm_mean
            
            for i in range(batch_size):
                result = {
                    "scan_id": batch.get("scan_id", [""] * batch_size)[i] if "scan_id" in batch else "",
                    "peptide": batch["peptide"][i],
                }
                if task == 'ccs':
                    result["charge"] = int(batch["charge"][i])
                
                if task == 'rt':
                    true_norm = float(property_true_normalized[i])
                    true_raw = float(property_true[i])
                    result["rt_pred_normalized"] = float(property_pred_normalized[i])
                    result["rt_true_normalized"] = None if np.isnan(true_norm) else true_norm
                    result["irt_pred"] = float(property_pred[i])
                    result["rt_pred"] = None
                    result["rt_true"] = None if np.isnan(true_raw) else true_raw
                else:
                    true_norm = float(property_true_normalized[i])
                    true_raw = float(property_true[i])
                    result["ccs_pred_normalized"] = float(property_pred_normalized[i])
                    result["ccs_true_normalized"] = None if np.isnan(true_norm) else true_norm
                    result["ccs_pred"] = float(property_pred[i])
                    result["ccs_true"] = None if np.isnan(true_raw) else true_raw
                
                results.append(result)

    return results

