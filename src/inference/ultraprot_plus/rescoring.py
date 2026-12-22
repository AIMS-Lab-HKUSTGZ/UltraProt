"""Run-adaptive, identity-blind candidate rescoring for UltraProt+ (Algorithm S1).

Implements Supplementary Note 3 from the pi-UltraProt manuscript:
1. Feature transform: negate ``rt_error``, ``precursor_error``, and ``fragment_error``;
   transform ``matched_ions`` via ``log(1 + x)``.
2. Within-RAW robust standardization: median-center finite values, divide by
   ``1.4826 * MAD`` (falling back to standard deviation, then ``1.0``), clip to
   ``[-6, 6]``, impute missing normalized values with ``0.0``, and append 9 binary
   missingness indicators (18 features total).
3. Identity-blind consensus pseudo-labels: spectra whose finite ``native_score`` (R)
   and ``tf_mean_logp`` (T) attain a strictly unique maximum at the same candidate
   ``i*`` with at least one competing candidate ``j`` satisfying ``R_j < R_i*`` and
   ``T_j < T_i*``. Candidate ``i*`` gets ``y = 1``; all strictly double-dominated
   alternatives ``j`` get ``y = 0``. Target/decoy annotations are strictly excluded.
4. Deterministic CatBoost binary classifier: 200 depth-3 trees, learning rate 0.05,
   L2 leaf regularization 3.0, Logloss, equal sample weights, ``random_seed=17``,
   ``thread_count=2``, and no early stopping.
5. Candidate-pool softmax null competition:
   ``S_{si} = m_{si} - log(1 + sum_{j in C_s} exp(m_{sj}))``.
6. Target-decoy competition (TDC): top-1 winner per spectrum (exact target-decoy ties
   favor the decoy), complete equal-score blocks, ``min(1, (D + 1) / T)`` (``1.0``
   when ``T == 0``), and reverse cumulative minimum for PSM and peptide q-values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    from .schema import COMMON_FEATURES
except Exception:  # pragma: no cover - allows importing rescoring without polars
    COMMON_FEATURES = (
        "native_score",
        "tf_mean_logp",
        "spectral_cosine",
        "rt_error",
        "fragment_coverage",
        "matched_intensity",
        "matched_ions",
        "precursor_error",
        "fragment_error",
    )

ERROR_FEATURES = frozenset({"rt_error", "precursor_error", "fragment_error"})
LOG1P_FEATURES = frozenset({"matched_ions"})
FORBIDDEN_IDENTITY_COLUMNS = frozenset({
    "is_decoy",
    "decoy",
    "target_decoy",
    "label",
    "is_target",
    "q_value",
    "qvalue",
    "pep",
})

MAD_SCALE = 1.4826
CLIP_BOUND = 6.0

DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 200,
    "depth": 3,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "loss_function": "Logloss",
    "random_seed": 17,
    "thread_count": 2,
    "verbose": False,
    "allow_writing_files": False,
}


@dataclass(frozen=True)
class RunRescoringSummary:
    """Audit statistics for a single within-RAW UltraProt+ fit."""

    source_run: str
    n_candidates: int
    n_spectra: int
    n_consensus_spectra: int
    n_positive_labels: int
    n_negative_labels: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_pandas(table: Any) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table.copy()
    if hasattr(table, "to_pandas") and callable(table.to_pandas):
        return table.to_pandas()
    return pd.DataFrame(table)


def _assert_no_identity_columns(columns: Sequence[str]) -> None:
    leaked = sorted(c for c in columns if c.lower() in FORBIDDEN_IDENTITY_COLUMNS)
    if leaked:
        raise ValueError(
            "Target/decoy or evaluation columns must be withheld during UltraProt+ "
            f"rescoring; found: {leaked}"
        )


def prepare_feature_matrix(
    df: pd.DataFrame,
    features: Sequence[str] = COMMON_FEATURES,
) -> tuple[np.ndarray, list[str]]:
    """Transform and robustly standardize evidence features within one RAW file.

    Returns ``(X, feature_names)`` where ``X`` has shape ``(N, 2 * len(features))``
    containing normalized finite values clipped to ``[-6, 6]`` (missing filled with
    ``0.0``) followed by binary missingness indicators (``1.0`` = missing, ``0.0`` = finite).
    """
    n_rows = len(df)
    n_feat = len(features)
    values = np.zeros((n_rows, n_feat), dtype=np.float64)
    missing = np.ones((n_rows, n_feat), dtype=np.float64)

    for j, name in enumerate(features):
        if name not in df.columns:
            continue
        raw = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        finite = np.isfinite(raw)
        if not finite.any():
            continue

        x = raw[finite]
        if name in ERROR_FEATURES:
            x = -x
        elif name in LOG1P_FEATURES:
            x = np.log1p(np.maximum(x, 0.0))

        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
        scale = MAD_SCALE * mad
        if not np.isfinite(scale) or scale <= 0.0:
            sd = float(np.std(x, ddof=0))
            scale = sd if (np.isfinite(sd) and sd > 0.0) else 1.0

        z = np.clip((x - med) / scale, -CLIP_BOUND, CLIP_BOUND)
        values[finite, j] = z
        missing[finite, j] = 0.0

    X = np.concatenate([values, missing], axis=1)
    names = [f"{f}_norm" for f in features] + [f"{f}_missing" for f in features]
    return X, names


def build_consensus_pseudo_labels(
    spectrum_ids: Sequence[Any],
    native_scores: Sequence[float],
    tf_scores: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Construct identity-blind positive/negative pseudo-labels within one RAW file.

    A spectrum contributes labeled examples iff, over candidates with both finite
    ``native_score`` (R) and ``tf_mean_logp`` (T):
    - ``R`` attains a strictly unique maximum at candidate ``i*``;
    - ``T`` attains a strictly unique maximum at the same candidate ``i*``;
    - at least one competing candidate ``j != i*`` satisfies ``R_j < R_i*`` and ``T_j < T_i*``.

    Candidate ``i*`` is labeled ``1`` and every strictly double-dominated alternative
    ``j`` is labeled ``0``.
    """
    spec_arr = np.asarray(spectrum_ids)
    r_arr = pd.to_numeric(pd.Series(native_scores), errors="coerce").to_numpy(dtype=np.float64)
    t_arr = pd.to_numeric(pd.Series(tf_scores), errors="coerce").to_numpy(dtype=np.float64)

    groups: dict[Any, list[int]] = {}
    for idx, sid in enumerate(spec_arr):
        groups.setdefault(sid, []).append(idx)

    pos_indices: list[int] = []
    neg_indices: list[int] = []
    n_consensus = 0

    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        valid_mask = np.isfinite(r_arr[idx_arr]) & np.isfinite(t_arr[idx_arr])
        if int(valid_mask.sum()) < 2:
            continue

        v_idx = idx_arr[valid_mask]
        rv = r_arr[v_idx]
        tv = t_arr[v_idx]

        r_max = float(rv.max())
        r_winners = np.flatnonzero(rv == r_max)
        if len(r_winners) != 1:
            continue

        t_max = float(tv.max())
        t_winners = np.flatnonzero(tv == t_max)
        if len(t_winners) != 1 or r_winners[0] != t_winners[0]:
            continue

        w = int(r_winners[0])
        dominated = (rv < r_max) & (tv < t_max)
        if not dominated.any():
            continue

        n_consensus += 1
        pos_indices.append(int(v_idx[w]))
        neg_indices.extend(int(i) for i in v_idx[dominated])

    labeled_idx = np.asarray(pos_indices + neg_indices, dtype=np.int64)
    y = np.concatenate([
        np.ones(len(pos_indices), dtype=np.int32),
        np.zeros(len(neg_indices), dtype=np.int32),
    ])
    if len(labeled_idx) > 0:
        order = np.argsort(labeled_idx, kind="mergesort")
        labeled_idx = labeled_idx[order]
        y = y[order]

    stats = {
        "n_spectra": len(groups),
        "n_consensus_spectra": n_consensus,
        "n_positive_labels": len(pos_indices),
        "n_negative_labels": len(neg_indices),
    }
    return labeled_idx, y, stats


def softmax_null_competition(
    spectrum_ids: Sequence[Any],
    margins: Sequence[float],
) -> np.ndarray:
    """Compute candidate-pool softmax null-competition scores:

    ``S_{si} = m_{si} - log(1 + sum_{j in C_s} exp(m_{sj}))``.
    """
    spec_arr = np.asarray(spectrum_ids)
    m_arr = np.asarray(margins, dtype=np.float64)
    scores = np.full_like(m_arr, np.nan, dtype=np.float64)

    groups: dict[Any, list[int]] = {}
    for idx, sid in enumerate(spec_arr):
        groups.setdefault(sid, []).append(idx)

    for idxs in groups.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        ms = m_arr[idx_arr]
        if not np.isfinite(ms).all():
            finite = np.isfinite(ms)
            if not finite.any():
                continue
            mf = ms[finite]
            mx = float(mf.max())
            lse = mx + float(np.log(np.exp(mf - mx).sum()))
            denom = float(np.logaddexp(0.0, lse))
            scores[idx_arr[finite]] = mf - denom
        else:
            mx = float(ms.max())
            lse = mx + float(np.log(np.exp(ms - mx).sum()))
            denom = float(np.logaddexp(0.0, lse))
            scores[idx_arr] = ms - denom

    return scores


def fit_and_rescore_run(
    evidence: Any,
    *,
    source_run: str = "run_0",
    spectrum_col: str = "spectrum_id",
    features: Sequence[str] = COMMON_FEATURES,
    catboost_params: Mapping[str, Any] | None = None,
    allow_identity_columns: bool = False,
) -> tuple[np.ndarray, np.ndarray, RunRescoringSummary]:
    """Fit one deterministic within-RAW CatBoost model and score every candidate."""
    df = _to_pandas(evidence)
    if not allow_identity_columns:
        _assert_no_identity_columns(df.columns)
    if spectrum_col not in df.columns:
        raise KeyError(f"Missing spectrum column '{spectrum_col}'")
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(
            f"Missing required evidence feature columns: {missing_features}. "
            "Complete all 9 evidence features (via FrozenEvidenceModels.complete / `complete-evidence`) before rescoring."
        )

    X, _ = prepare_feature_matrix(df, features=features)
    labeled_idx, y, stats = build_consensus_pseudo_labels(
        df[spectrum_col].to_numpy(),
        df["native_score"].to_numpy() if "native_score" in df.columns else np.full(len(df), np.nan),
        df["tf_mean_logp"].to_numpy() if "tf_mean_logp" in df.columns else np.full(len(df), np.nan),
    )

    if stats["n_positive_labels"] == 0 or stats["n_negative_labels"] == 0:
        nan_vec = np.full(len(df), np.nan, dtype=np.float64)
        summary = RunRescoringSummary(
            source_run=str(source_run),
            n_candidates=len(df),
            status="skipped_no_consensus_pseudo_labels",
            **stats,
        )
        return nan_vec, nan_vec, summary

    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "catboost is required for UltraProt+ run-adaptive rescoring. "
            "Install it with: pip install catboost==1.2.10"
        ) from exc

    params = dict(DEFAULT_CATBOOST_PARAMS)
    if catboost_params:
        params.update(catboost_params)

    clf = CatBoostClassifier(**params)
    clf.fit(X[labeled_idx], y)
    margins = np.asarray(
        clf.predict(X, prediction_type="RawFormulaVal"),
        dtype=np.float64,
    ).reshape(-1)
    scores = softmax_null_competition(df[spectrum_col].to_numpy(), margins)

    summary = RunRescoringSummary(
        source_run=str(source_run),
        n_candidates=len(df),
        status="rescored",
        **stats,
    )
    return margins, scores, summary


def rescore_runs(
    evidence: Any,
    *,
    run_col: str = "source_run",
    spectrum_col: str = "spectrum_id",
    features: Sequence[str] = COMMON_FEATURES,
    catboost_params: Mapping[str, Any] | None = None,
    allow_identity_columns: bool = False,
    allow_single_run_fallback: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run identity-blind UltraProt+ rescoring independently within each RAW file.

    Returns ``(scored_df, run_summaries)`` appending ``ultraprot_plus_margin`` and
    ``ultraprot_plus_score`` without changing row order or filtering rows.
    """
    df = _to_pandas(evidence)
    if not allow_identity_columns:
        _assert_no_identity_columns(df.columns)
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(
            f"Missing required evidence feature columns: {missing_features}. "
            "Complete all 9 evidence features before running rescore_runs()."
        )

    margins = np.full(len(df), np.nan, dtype=np.float64)
    scores = np.full(len(df), np.nan, dtype=np.float64)
    summaries: list[dict[str, Any]] = []

    if run_col not in df.columns:
        if not allow_single_run_fallback:
            raise ValueError(
                f"Missing run column '{run_col}'. Include '{run_col}' for per-RAW rescoring, "
                "or pass allow_single_run_fallback=True (--allow-single-run) for an explicit single-run table."
            )
        m, s, summary = fit_and_rescore_run(
            df,
            source_run="default_run",
            spectrum_col=spectrum_col,
            features=features,
            catboost_params=catboost_params,
            allow_identity_columns=allow_identity_columns,
        )
        margins[:] = m
        scores[:] = s
        summaries.append(summary.to_dict())
    else:
        if df[run_col].isna().any():
            raise ValueError(
                f"Found {int(df[run_col].isna().sum())} row(s) with missing '{run_col}'. "
                "Every candidate must belong to an explicit source run."
            )
        for run_name in sorted(df[run_col].unique(), key=str):
            mask = (df[run_col] == run_name).to_numpy()
            pos = np.flatnonzero(mask)
            part = df.iloc[pos]
            m, s, summary = fit_and_rescore_run(
                part,
                source_run=str(run_name),
                spectrum_col=spectrum_col,
                features=features,
                catboost_params=catboost_params,
                allow_identity_columns=allow_identity_columns,
            )
            margins[pos] = m
            scores[pos] = s
            summaries.append(summary.to_dict())

    out = df.copy()
    out["ultraprot_plus_margin"] = margins
    out["ultraprot_plus_score"] = scores
    return out, summaries


def select_top_psm_per_spectrum(
    table: Any,
    score_col: str,
    *,
    spectrum_col: str = "spectrum_id",
    decoy_col: str | None = "is_decoy",
    run_col: str | None = "source_run",
) -> pd.DataFrame:
    """Retain the highest-scoring candidate per spectrum (scoped by ``run_col`` when present).

    When ``decoy_col`` is provided, exact score ties favor the decoy (standard TDC rule).
    Pass ``decoy_col=None`` for identity-blind top-1 selection directly on ``rescore`` outputs.
    """
    df = _to_pandas(table)
    scores = pd.to_numeric(df[score_col], errors="coerce")
    df = df.loc[np.isfinite(scores)].copy()
    if df.empty:
        return df

    group_cols = (
        [run_col, spectrum_col]
        if (run_col is not None and run_col in df.columns and run_col != spectrum_col)
        else [spectrum_col]
    )

    df["_score_sort"] = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=np.float64)
    if decoy_col is None:
        df["_decoy_sort"] = np.int8(0)
    else:
        if decoy_col not in df.columns:
            raise ValueError(
                f"Column '{decoy_col}' not found in table (UltraProt+ rescore outputs are identity-blind). "
                "Merge your target/decoy sidecar before TDC evaluation, or pass decoy_col=None for "
                "identity-blind top-1 selection."
            )
        df["_decoy_sort"] = df[decoy_col].astype(bool).astype(np.int8)
    df = df.sort_values(
        by=[*group_cols, "_score_sort", "_decoy_sort"],
        ascending=[*([True] * len(group_cols)), False, False],
        kind="mergesort",
    )
    winners = df.drop_duplicates(subset=group_cols, keep="first").drop(
        columns=["_score_sort", "_decoy_sort"]
    )
    return winners.reset_index(drop=True)


def compute_tdc_qvalues(
    scores: Sequence[float],
    is_decoy: Sequence[bool],
) -> np.ndarray:
    """Target-decoy competition q-values over complete equal-score blocks.

    Uses ``FDR = min(1, (D + 1) / T)`` (``1.0`` when ``T == 0``) evaluated at the end
    of every equal-score block in decreasing score order, followed by reverse cumulative
    minimization.
    """
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(is_decoy, dtype=bool)
    n = len(s)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("All scores passed to compute_tdc_qvalues must be finite.")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    d_sorted = d[order]

    cum_d = np.cumsum(d_sorted, dtype=np.int64)
    cum_t = np.cumsum(~d_sorted, dtype=np.int64)

    block_ends = np.flatnonzero(np.r_[s_sorted[:-1] != s_sorted[1:], True])
    block_starts = np.r_[0, block_ends[:-1] + 1]

    fdr_sorted = np.ones(n, dtype=np.float64)
    for start, end in zip(block_starts, block_ends):
        t_val = int(cum_t[end])
        d_val = int(cum_d[end])
        block_fdr = 1.0 if t_val == 0 else min(1.0, (d_val + 1.0) / t_val)
        fdr_sorted[start : end + 1] = block_fdr

    q_sorted = np.minimum.accumulate(fdr_sorted[::-1])[::-1]
    q = np.empty(n, dtype=np.float64)
    q[order] = q_sorted
    return q


def compute_peptide_qvalues(
    spectrum_winners: Any,
    score_col: str,
    *,
    peptide_col: str = "peptide",
    decoy_col: str = "is_decoy",
) -> pd.DataFrame:
    """Independent peptide-level TDC q-values from unfiltered spectrum-winning PSMs."""
    df = _to_pandas(spectrum_winners)
    best_pep = select_top_psm_per_spectrum(
        df,
        score_col=score_col,
        spectrum_col=peptide_col,
        decoy_col=decoy_col,
        run_col=None,
    )
    if best_pep.empty:
        best_pep["peptide_q_value"] = np.empty(0, dtype=np.float64)
        return best_pep
    best_pep["peptide_q_value"] = compute_tdc_qvalues(
        best_pep[score_col].to_numpy(dtype=np.float64),
        best_pep[decoy_col].astype(bool).to_numpy(),
    )
    return best_pep
