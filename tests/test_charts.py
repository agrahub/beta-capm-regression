"""Unit tests for beta_capm_regression.charts."""

from __future__ import annotations

from typing import cast

import pandas as pd
import plotly.graph_objects as go
import pytest

import beta_capm_regression.capm as capm_mod
import beta_capm_regression.charts as charts_mod


@pytest.fixture
def multi_results(
    synthetic_prices: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, capm_mod.CAPMResult], pd.Series, float]:
    returns = synthetic_prices.pct_change().dropna()
    rf = pd.Series(0.00015, index=returns.index, name="RF")
    annual_rf = (1.0 + 0.00015) ** 252 - 1.0
    results = capm_mod.run_multi_capm(
        asset_returns=cast(pd.DataFrame, returns[["AAPL", "MSFT"]]),
        benchmark_returns=cast(pd.Series, returns["^GSPC"]),
        rf_period_returns=rf,
        periods_per_year=252,
        annual_rf_mean=annual_rf,
    )
    return returns, results, rf, annual_rf


def test_build_capm_scatter_figure_structure(
    multi_results: tuple[
        pd.DataFrame, dict[str, capm_mod.CAPMResult], pd.Series, float
    ],
) -> None:
    _, results, _, _ = multi_results
    fig = charts_mod.build_capm_scatter_figure(results["AAPL"])

    assert isinstance(fig, go.Figure)
    # CI band + scatter points + OLS fit line
    assert len(tuple(fig.data)) == 3
    assert "AAPL" in (fig.layout.title.text or "")


def test_build_rolling_beta_figure_single_and_multi(
    multi_results: tuple[
        pd.DataFrame, dict[str, capm_mod.CAPMResult], pd.Series, float
    ],
) -> None:
    returns, results, rf, _ = multi_results
    rolling = capm_mod.compute_rolling_beta(
        cast(pd.DataFrame, returns[["AAPL", "MSFT"]]),
        cast(pd.Series, returns["^GSPC"]),
        rf,
        window=60,
    )
    fig_multi = charts_mod.build_rolling_beta_figure(rolling, "^GSPC")
    assert isinstance(fig_multi, go.Figure)
    assert len(tuple(fig_multi.data)) == 2

    fig_single = charts_mod.build_rolling_beta_figure(
        cast(pd.DataFrame, rolling[["AAPL"]]),
        "^GSPC",
        static_betas={"AAPL": results["AAPL"].beta},
    )
    assert isinstance(fig_single, go.Figure)
    assert len(tuple(fig_single.data)) == 1


def test_build_sml_figure_includes_line_and_assets(
    multi_results: tuple[
        pd.DataFrame, dict[str, capm_mod.CAPMResult], pd.Series, float
    ],
) -> None:
    returns, results, _, annual_rf = multi_results
    sml = capm_mod.compute_sml_data(
        results=results,
        benchmark_returns=cast(pd.Series, returns["^GSPC"]),
        annual_rf_mean=annual_rf,
        periods_per_year=252,
    )
    fig = charts_mod.build_sml_figure(sml)
    assert isinstance(fig, go.Figure)
    assert len(tuple(fig.data)) >= 2


def test_build_residual_diagnostic_figures(
    multi_results: tuple[
        pd.DataFrame, dict[str, capm_mod.CAPMResult], pd.Series, float
    ],
) -> None:
    _, results, _, _ = multi_results
    fig_scatter = charts_mod.build_residuals_vs_fitted_figure(results["AAPL"])
    fig_hist = charts_mod.build_residuals_histogram_figure(results["AAPL"])

    assert isinstance(fig_scatter, go.Figure)
    assert isinstance(fig_hist, go.Figure)
    assert len(tuple(fig_scatter.data)) == 1
    assert len(tuple(fig_hist.data)) == 1
