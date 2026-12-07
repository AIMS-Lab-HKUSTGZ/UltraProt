import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


def ohem_l1_loss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    ohem_ratio: float = 0.7,
) -> torch.Tensor:
    """
    Online Hard Example Mining (OHEM) with L1 loss.

    Selects the highest-loss fragment peaks across the entire batch to prevent the model
    from collapsing toward predicting background zeros.

    Args:
        predictions: Predicted intensities of shape [batch_size, num_ions].
        labels: Ground-truth intensities of shape [batch_size, num_ions].
        ohem_ratio: Fraction of hardest peaks retained across the batch (default: 0.7).

    Returns:
        Scalar OHEM-selected L1 loss.
    """
    per_element_loss = F.l1_loss(predictions, labels, reduction='none')
    return _ohem_loss_impl(per_element_loss, ohem_ratio)


def ohem_mse_loss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    ohem_ratio: float = 0.7,
) -> torch.Tensor:
    """
    Online Hard Example Mining (OHEM) with MSE loss.

    Selects the highest-loss fragment peaks across the entire batch to prevent the model
    from collapsing toward predicting background zeros.

    Args:
        predictions: Predicted intensities of shape [batch_size, num_ions].
        labels: Ground-truth intensities of shape [batch_size, num_ions].
        ohem_ratio: Fraction of hardest peaks retained across the batch (default: 0.7).

    Returns:
        Scalar OHEM-selected MSE loss.
    """
    per_element_loss = F.mse_loss(predictions, labels, reduction='none')
    return _ohem_loss_impl(per_element_loss, ohem_ratio)


def _ohem_loss_impl(per_element_loss: torch.Tensor, ohem_ratio: float) -> torch.Tensor:
    """Shared OHEM implementation: flatten per-element losses and average the top-k hardest entries."""
    flat_loss = per_element_loss.view(-1)
    total_elements = flat_loss.size(0)
    num_kept = max(1, int(total_elements * ohem_ratio))
    sorted_loss, _ = torch.sort(flat_loss, descending=True)
    return sorted_loss[:num_kept].mean()


def masked_spectral_cosine(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    valid_ion_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-spectrum FP32 cosines and the rows with measurable signal."""
    if predictions.ndim != 2 or predictions.shape != labels.shape:
        raise ValueError("Predictions and labels must have the same [batch, ions] shape")
    if valid_ion_mask.dtype != torch.bool or valid_ion_mask.shape != labels.shape:
        raise ValueError("valid_ion_mask must be a boolean tensor matching the labels")
    pred, target = predictions.float(), labels.float()
    if not (torch.isfinite(pred).all() and torch.isfinite(target).all()):
        raise FloatingPointError("Non-finite fragment intensities")

    # An eligible ion without a measured peak has target zero and remains in the norm.
    pred = pred * valid_ion_mask
    target = target * valid_ion_mask
    pred_norm = torch.linalg.vector_norm(pred, dim=1)
    target_norm = torch.linalg.vector_norm(target, dim=1)
    denominator = pred_norm.clamp_min(1e-8) * target_norm.clamp_min(1e-8)
    cosine = ((pred * target).sum(dim=1) / denominator).clamp(-1.0, 1.0)
    return cosine, target_norm > 0


def spectral_contrast_loss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    valid_ion_mask: torch.Tensor,
    *,
    distributed: bool = False,
) -> torch.Tensor:
    """Mean normalized angular loss over spectra with nonzero masked targets."""
    cosine, usable = masked_spectral_cosine(predictions, labels, valid_ion_mask)
    losses = 2.0 * torch.acos(cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)) / math.pi

    # DDP averages gradients across workers. Weight each spectrum equally even
    # when a worker has no usable targets in its local batch.
    count = usable.sum()
    world_size = 1
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(count)
        world_size = dist.get_world_size()
    if count.item() == 0:
        raise ValueError("No spectra with nonzero masked targets in the training batch")
    return losses[usable].sum() * world_size / count


def cosine_similarity_loss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched cosine similarity loss.

    Args:
        predictions: Predicted intensities of shape [batch_size, dim].
        labels: Ground-truth intensities of shape [batch_size, dim].
        eps: Small constant for numerical stability.

    Returns:
        Tuple of (cos_loss, cos_sim), where cos_loss = 1 - mean cosine similarity.
    """
    pred_norm = torch.linalg.norm(predictions, dim=1)
    label_norm = torch.linalg.norm(labels, dim=1)
    valid = label_norm > eps

    if valid.sum() == 0:
        zero = torch.tensor(0.0, device=predictions.device)
        return zero, zero

    pred = predictions[valid]
    label = labels[valid]
    cos_sim = torch.sum(pred * label, dim=1) / (
        torch.linalg.norm(pred, dim=1) * torch.linalg.norm(label, dim=1) + eps
    )
    avg_cos_sim = cos_sim.mean()
    cos_loss = 1.0 - avg_cos_sim
    return cos_loss, avg_cos_sim
