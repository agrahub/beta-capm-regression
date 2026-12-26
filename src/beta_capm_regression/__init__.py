"""Public package interface for Beta & CAPM Regression."""

from beta_capm_regression.capm import (
    CAPMResult,
    SMLData,
    compute_rolling_beta,
    compute_sml_data,
    run_capm_regression,
    run_multi_capm,
    summarize_capm_results,
)
from beta_capm_regression.data import (
    DEFAULT_BENCHMARK,
    DEFAULT_TICKERS,
    AlignedCAPMData,
    load_aligned_dataset,
)

__all__ = [
    "AlignedCAPMData",
    "CAPMResult",
    "DEFAULT_BENCHMARK",
    "DEFAULT_TICKERS",
    "SMLData",
    "compute_rolling_beta",
    "compute_sml_data",
    "load_aligned_dataset",
    "run_capm_regression",
    "run_multi_capm",
    "summarize_capm_results",
]
