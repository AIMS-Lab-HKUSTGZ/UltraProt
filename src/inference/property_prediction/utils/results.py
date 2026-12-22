"""Result export, evaluation, and iRT-to-RT calibration utilities for property prediction."""

from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


def save_results_to_csv(
    results: List[Dict],
    output_path: Path,
    task: str = "rt",  # 'rt' or 'ccs'
):
    """
    Save property prediction results to a CSV file.

    Args:
        results: List of prediction result dictionaries.
        output_path: Output CSV file path.
        task: Prediction task, either 'rt' or 'ccs'.
    """
    assert task in ["rt", "ccs"], f"task must be 'rt' or 'ccs', got '{task}'"

    data = []
    for result in results:
        row = {
            "scan_id": result.get("scan_id", ""),
            "peptide": result.get("peptide", ""),
        }

        if "charge" in result:
            row["charge"] = result["charge"]

        if task == "rt":
            # rt_pred may be None prior to iRT-to-RT calibration; use .get()
            row.update(
                {
                    "rt_pred_normalized": result["rt_pred_normalized"],
                    "rt_true_normalized": result["rt_true_normalized"],
                    "irt_pred": result["irt_pred"],
                    "rt_pred": result.get("rt_pred"),
                    "rt_true": result["rt_true"],
                }
            )
        else:
            row.update(
                {
                    "ccs_pred_normalized": result["ccs_pred_normalized"],
                    "ccs_true_normalized": result["ccs_true_normalized"],
                    "ccs_pred": result["ccs_pred"],
                    "ccs_true": result["ccs_true"],
                }
            )

        data.append(row)

    # Build DataFrame and export to CSV
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False, encoding="utf-8")


def calculate_mse_from_csv(csv_path: Path, task: str = None) -> dict:
    """
    Compute evaluation metrics (MAE and R^2) from a property prediction CSV file.

    Note:
        For RT tasks, calibrated ``rt_pred`` and ``rt_true`` columns are used when available,
        falling back to normalized iRT columns otherwise.

    Args:
        csv_path: Path to the input CSV file.
        task: Prediction task ('rt' or 'ccs'). Inferred automatically if None.

    Returns:
        Dictionary containing MAE and R^2 metrics for the specified task.
    """
    df = pd.read_csv(csv_path)

    # Infer task from available columns
    if task is None:
        if "rt_pred_normalized" in df.columns or "rt_pred" in df.columns:
            task = "rt"
        elif "ccs_pred_normalized" in df.columns or "ccs_pred" in df.columns:
            task = "ccs"
        else:
            raise ValueError("Cannot infer task: CSV must contain RT or CCS prediction columns.")

    assert task in ["rt", "ccs"], f"task must be 'rt' or 'ccs', got '{task}'"

    # Select evaluation columns using matched non-null pairs (never mix uncalibrated iRT with raw minutes)
    eval_space = None
    unit = None
    pred_col = None
    true_col = None

    if task == "rt":
        if {"rt_pred", "rt_true"}.issubset(df.columns) and df[["rt_pred", "rt_true"]].dropna().shape[0] > 0:
            pred_col, true_col = "rt_pred", "rt_true"
            eval_space, unit = "calibrated_rt", "min"
        elif (
            {"rt_pred_normalized", "rt_true_normalized"}.issubset(df.columns)
            and df[["rt_pred_normalized", "rt_true_normalized"]].dropna().shape[0] > 0
        ):
            pred_col, true_col = "rt_pred_normalized", "rt_true_normalized"
            eval_space, unit = "normalized_irt", "normalized iRT"
        else:
            metrics = {
                "MAE_RT": None,
                "R²_RT": None,
                "eval_space": "uncalibrated",
                "unit": None,
                "n_valid": 0,
            }
            if {"irt_pred", "rt_true"}.issubset(df.columns):
                paired = df[["irt_pred", "rt_true"]].dropna()
                if len(paired) >= 2 and paired["irt_pred"].std(ddof=0) > 0 and paired["rt_true"].std(ddof=0) > 0:
                    metrics["pearson_r_irt_vs_rt"] = float(np.corrcoef(paired["irt_pred"], paired["rt_true"])[0, 1])
                    metrics["n_paired_irt_rt"] = int(len(paired))
            return metrics
    else:
        if {"ccs_pred", "ccs_true"}.issubset(df.columns) and df[["ccs_pred", "ccs_true"]].dropna().shape[0] > 0:
            pred_col, true_col = "ccs_pred", "ccs_true"
            eval_space, unit = "ccs", "Å²"
        else:
            return {
                "MAE_CCS": None,
                "R²_CCS": None,
                "eval_space": "unlabeled",
                "unit": None,
                "n_valid": 0,
            }

    valid = df[[pred_col, true_col]].dropna()
    pred = valid[pred_col].to_numpy(dtype=float)
    true = valid[true_col].to_numpy(dtype=float)

    # Compute metrics
    errors = pred - true
    mae = float(np.abs(errors).mean())
    ss_res = float(((true - pred) ** 2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    metrics = {
        f"MAE_{task.upper()}": mae,
        f"R²_{task.upper()}": r2,
        "eval_space": eval_space,
        "unit": unit,
        "n_valid": int(len(valid)),
    }

    return metrics


def _fit_loess_calibrator(
    irt: np.ndarray,
    rt: np.ndarray,
    fracs: Tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    tol: float = 0.05,
    max_iter: int = 5,
    trim_q: float = 0.999999,
    show_progress: bool = True,
):
    """Fit an iRT-to-RT mapping via LOESS with iterative outlier trimming. Returns a callable mapper or None."""
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
    except ImportError as exc:
        raise ImportError(
            "statsmodels is required for LOESS iRT-to-RT calibration. Install with: pip install statsmodels"
        ) from exc

    if len(irt) < 5:
        return None

    x_fit, y_fit = irt.copy(), rt.copy()
    best_frac = fracs[0]

    iter_range = range(max_iter)
    if show_progress:
        iter_range = tqdm(iter_range, desc="LOESS fitting iterations", unit="iter")

    for _ in iter_range:
        best_med = None
        best_pred = None
        frac_range = fracs
        if show_progress:
            frac_range = tqdm(fracs, desc="  Evaluating frac", leave=False, unit="frac")
        for frac in frac_range:
            pred = lowess(endog=y_fit, exog=x_fit, frac=frac, return_sorted=False)
            med_err = np.median(np.abs(pred - y_fit))
            if best_med is None or med_err < best_med:
                best_med = med_err
                best_pred = pred
                best_frac = frac
        if best_med is not None and best_med < tol:
            break
        abs_err = np.abs(best_pred - y_fit)
        thresh = np.quantile(abs_err, trim_q)
        mask = abs_err <= thresh
        if mask.sum() == len(x_fit):
            break
        x_fit, y_fit = x_fit[mask], y_fit[mask]
        if show_progress:
            iter_range.set_postfix({"remaining": len(x_fit), "median_err": f"{best_med:.4f}"})

    final_pred = lowess(endog=y_fit, exog=x_fit, frac=best_frac, return_sorted=True)
    x_sorted, y_sorted = final_pred[:, 0], final_pred[:, 1]

    def mapper(x_new: np.ndarray) -> np.ndarray:
        return np.interp(x_new, x_sorted, y_sorted, left=y_sorted[0], right=y_sorted[-1])

    return mapper


def calibrate_irt_to_rt_from_csv(
    csv_path: Path,
    output_path: Optional[Path] = None,
    fracs: Tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    tol: float = 0.05,
    max_iter: int = 5,
    trim_q: float = 0.999999,
    show_progress: bool = True,
) -> Path:
    """
    Fit an iRT-to-RT LOESS calibration curve from a prediction CSV and calibrate all predicted rows.

    Only rows with non-null ground-truth RT values are used during fitting, while the learned
    mapping is applied to every row containing an iRT / uncalibrated prediction.

    Args:
        csv_path: Input CSV path (typically produced by ``save_results_to_csv``).
        output_path: Output CSV path; defaults to ``<stem>_calibrated.csv`` alongside ``csv_path``.
        fracs: Candidate LOESS smoothing fractions to evaluate.
        tol: Median absolute error convergence threshold.
        max_iter: Maximum number of iterative outlier-trimming rounds.
        trim_q: Upper quantile threshold for trimming high-error residuals.
        show_progress: Whether to display progress logs and progress bars.

    Returns:
        Path to the calibrated CSV file.
    """
    if show_progress:
        print(f"Reading CSV file: {csv_path.name}")
    
    # Read large CSV files in chunks to display progress
    file_size = csv_path.stat().st_size / (1024 * 1024)  # MB
    if file_size > 10:  # Stream files larger than 10 MB in chunks
        chunks = []
        chunk_size = 10000
        total_rows = sum(1 for _ in open(csv_path, 'r')) - 1  # Exclude header
        with tqdm(total=total_rows, desc="Reading CSV", unit="rows") as pbar:
            for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
                chunks.append(chunk)
                pbar.update(len(chunk))
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.read_csv(csv_path)

    if show_progress:
        print(f"  Total rows: {len(df):,}")

    # Determine the iRT / uncalibrated RT column:
    #   1. Explicit uncalibrated column `rt_pred_uncalibrated`
    #   2. Explicit iRT column `irt_pred`
    #   3. Fallback to normalized prediction `rt_pred_normalized`
    if "rt_pred_uncalibrated" in df.columns:
        irt_col = "rt_pred_uncalibrated"
    elif "irt_pred" in df.columns:
        irt_col = "irt_pred"
    elif "rt_pred_normalized" in df.columns:
        irt_col = "rt_pred_normalized"
    else:
        raise ValueError(
            "No calibratable prediction column found in CSV; expected at least one of "
            "`rt_pred_uncalibrated`, `irt_pred`, or `rt_pred_normalized`."
        )

    if "rt_true" not in df.columns:
        raise ValueError("Missing required column in CSV: rt_true")

    # Fit only on rows with ground-truth RT
    if show_progress:
        print("Filtering data points for calibration fitting...")
    mask_fit = df["rt_true"].notna() & df[irt_col].notna()
    fit_count_total = mask_fit.sum()
    if fit_count_total < 2:
        raise ValueError("Fewer than 2 valid (iRT, RT) pairs available for calibration fitting.")

    # Subsample up to 5,000 valid points without replacement for LOESS fitting
    sample_size = min(5000, fit_count_total)
    fit_indices_all = df.index[mask_fit]
    fit_indices_sample = np.random.choice(fit_indices_all, size=sample_size, replace=False)

    if show_progress:
        print(f"  Valid points for fitting: {fit_count_total:,} / {len(df):,}")
        print(f"  Randomly sampled points for LOESS fitting: {sample_size:,}")

    fit_df = df.loc[fit_indices_sample].copy()
    irt_arr = fit_df[irt_col].to_numpy(dtype=float)
    rt_arr = fit_df["rt_true"].to_numpy(dtype=float)

    # Fit iRT-to-RT mapping using LOESS
    if show_progress:
        print("Fitting LOESS calibrator...")
    mapper = _fit_loess_calibrator(
        irt_arr,
        rt_arr,
        fracs=fracs,
        tol=tol,
        max_iter=max_iter,
        trim_q=trim_q,
        show_progress=show_progress,
    )
    if mapper is None:
        raise ValueError("LOESS fitting failed; unable to construct iRT-to-RT mapping.")

    # Calibrate all rows containing an iRT / uncalibrated prediction
    if show_progress:
        print("Calibrating predictions...")
    mask_all_pred = df[irt_col].notna()
    if mask_all_pred.any():
        irt_all = df.loc[mask_all_pred, irt_col].to_numpy(dtype=float)
        pred_count = len(irt_all)
        
        # Process in batches to display progress
        batch_size = 10000
        rt_calibrated = np.zeros_like(irt_all)
        with tqdm(total=pred_count, desc="Calibrating predictions", unit="rows") as pbar:
            for i in range(0, pred_count, batch_size):
                end_idx = min(i + batch_size, pred_count)
                rt_calibrated[i:end_idx] = mapper(irt_all[i:end_idx])
                pbar.update(end_idx - i)
        
        df.loc[mask_all_pred, "rt_pred"] = rt_calibrated
        # Preserve the pre-calibration iRT / uncalibrated prediction in a dedicated column
        df.loc[mask_all_pred, "rt_irt_pred"] = irt_all
        
        if show_progress:
            print(f"  Calibrated {pred_count:,} predictions")

    # Determine output path
    if output_path is None:
        output_path = csv_path.with_name(csv_path.stem + "_calibrated.csv")

    if show_progress:
        print(f"Saving results to: {output_path.name}...")
    df.to_csv(output_path, index=False, encoding="utf-8")
    
    if show_progress:
        print(f"Calibration complete. Results saved to: {output_path}")
    
    return output_path


