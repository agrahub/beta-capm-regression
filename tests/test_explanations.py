"""Unit tests for beta_capm_regression.explanations."""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

import beta_capm_regression.capm as capm_mod
import beta_capm_regression.explanations as explanations_mod


@pytest.fixture
def sample_capm_result(synthetic_prices: pd.DataFrame) -> capm_mod.CAPMResult:
    returns = synthetic_prices.pct_change().dropna()
    rf = pd.Series(0.00015, index=returns.index, name="RF")
    return capm_mod.run_capm_regression(
        asset_returns=cast(pd.Series, returns["AAPL"]),
        benchmark_returns=cast(pd.Series, returns["^GSPC"]),
        rf_period_returns=rf,
        periods_per_year=252,
        annual_rf_mean=(1.0 + 0.00015) ** 252 - 1.0,
    )


def test_cross_market_rf_warning_logic() -> None:
    assert explanations_mod.cross_market_rf_warning("^GSPC") is None
    assert explanations_mod.cross_market_rf_warning("spy") is None

    warning = explanations_mod.cross_market_rf_warning("^JKSE")
    assert warning is not None
    assert "^JKSE" in warning
    assert "^IRX" in warning


def test_interpret_helpers_include_key_metrics(
    sample_capm_result: capm_mod.CAPMResult,
) -> None:
    beta_text = explanations_mod.interpret_beta(sample_capm_result)
    alpha_text = explanations_mod.interpret_alpha(sample_capm_result)
    r2_text = explanations_mod.interpret_r_squared(sample_capm_result)
    jb_text = explanations_mod.interpret_jarque_bera(sample_capm_result)

    assert "AAPL" in beta_text
    assert sample_capm_result.risk_label in beta_text
    assert "Alpha" in alpha_text
    assert "variance" in r2_text
    assert "Jarque-Bera" in jb_text


def test_tooltips_and_guides_populated() -> None:
    assert len(explanations_mod.SIDEBAR_TOOLTIPS) >= 7
    assert {"scatter", "rolling_beta", "sml", "diagnostics"} <= set(
        explanations_mod.SECTION_GUIDES.keys()
    )
    assert "OLS" in explanations_mod.FORMULA_REFERENCE_MD
