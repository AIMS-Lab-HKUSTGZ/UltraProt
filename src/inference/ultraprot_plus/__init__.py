"""Unified, identity-blind candidate evidence inference and rescoring for UltraProt+."""

from .rescoring import (
    COMMON_FEATURES,
    DEFAULT_CATBOOST_PARAMS,
    RunRescoringSummary,
    build_consensus_pseudo_labels,
    compute_peptide_qvalues,
    compute_tdc_qvalues,
    fit_and_rescore_run,
    prepare_feature_matrix,
    rescore_runs,
    select_top_psm_per_spectrum,
    softmax_null_competition,
)

SCHEMA_VERSION = "ultraprot-plus-input-v1"

__all__ = [
    "COMMON_FEATURES",
    "DEFAULT_CATBOOST_PARAMS",
    "SCHEMA_VERSION",
    "RunRescoringSummary",
    "build_consensus_pseudo_labels",
    "compute_peptide_qvalues",
    "compute_tdc_qvalues",
    "fit_and_rescore_run",
    "prepare_feature_matrix",
    "rescore_runs",
    "select_top_psm_per_spectrum",
    "softmax_null_competition",
]
