"""Unit tests for beta_capm_regression.capm."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.stattools import jarque_bera

import beta_capm_regression.capm as capm_mod


@pytest.mark.parametrize(
    ("beta", "expected"),
    [
        (-0.2, "Defensive"),
        (0.79, "Defensive"),
        (0.80, "Market-Like"),
        (1.00, "Market-Like"),
        (1.20, "Market-Like"),
        (1.21, "Aggressive"),
    ],
)
def test_classify_beta_boundary_values(beta: float, expected: str) -> None:
    assert capm_mod.classify_beta(beta) == expected


def test_annualize_return_simple_and_log() -> None:
    assert capm_mod.annualize_return(0.01, 12, "simple") == pytest.approx(
        (1.01**12) - 1.0, rel=1e-9
    )
    assert capm_mod.annualize_return(0.01, 12, "log") == pytest.approx(0.12, rel=1e-9)


def test_run_capm_regression_exact_noiseless_line(
    business_dates: pd.DatetimeIndex,
) -> None:
    idx = business_dates[:100]
    rng = np.random.default_rng(7)
    rf = pd.Series(0.00015, index=idx, name="RF")
    mkt_excess = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    mkt = mkt_excess + rf
    mkt.name = "^GSPC"

    true_alpha = 0.0003
    true_beta = 1.4
    asset = rf + true_alpha + true_beta * mkt_excess
    asset.name = "NVDA"

    res = capm_mod.run_capm_regression(
        asset_returns=asset,
        benchmark_returns=mkt,
        rf_period_returns=rf,
        periods_per_year=252,
        annual_rf_mean=(1.0 + 0.00015) ** 252 - 1.0,
        return_type="simple",
    )

    assert res.ticker == "NVDA"
    assert res.benchmark == "^GSPC"
    assert res.n_obs == 100
    assert res.beta == pytest.approx(true_beta, rel=1e-9)
    assert res.alpha_period == pytest.approx(true_alpha, rel=1e-9)
    assert res.r_squared == pytest.approx(1.0, abs=1e-9)
    assert res.residual_vol_period == pytest.approx(0.0, abs=1e-9)
    assert res.risk_label == "Aggressive"
    assert res.beta_significant is True


def test_run_capm_regression_matches_statsmodels_reference(
    business_dates: pd.DatetimeIndex,
) -> None:
    idx = business_dates[:150]
    rng = np.random.default_rng(123)
    rf = pd.Series(0.0002, index=idx, name="RF")
    mkt = pd.Series(rng.normal(0.0005, 0.012, len(idx)), index=idx, name="^GSPC")
    noise = rng.normal(0.0, 0.006, len(idx))
    asset = rf + 0.0001 + 1.1 * (mkt - rf) + noise
    asset.name = "MSFT"

    res = capm_mod.run_capm_regression(
        asset_returns=asset,
        benchmark_returns=mkt,
        rf_period_returns=rf,
        periods_per_year=252,
        annual_rf_mean=(1.0 + 0.0002) ** 252 - 1.0,
    )

    exog = sm.add_constant(mkt - rf, prepend=True)
    ref = sm.OLS(asset - rf, exog).fit()
    ref_jb = jarque_bera(ref.resid.to_numpy(dtype=float))

    assert res.beta == pytest.approx(float(ref.params.iloc[1]), rel=1e-9)
    assert res.alpha_period == pytest.approx(float(ref.params.iloc[0]), rel=1e-9)
    assert res.beta_se == pytest.approx(float(ref.bse.iloc[1]), rel=1e-9)
    assert res.r_squared == pytest.approx(float(ref.rsquared), rel=1e-9)
    assert res.adj_r_squared == pytest.approx(float(ref.rsquared_adj), rel=1e-9)
    assert res.jb_stat == pytest.approx(float(ref_jb[0]), rel=1e-9)
    assert res.jb_p_value == pytest.approx(float(ref_jb[1]), rel=1e-9)


def test_run_capm_regression_zero_variance_benchmark_raises(
    business_dates: pd.DatetimeIndex,
) -> None:
    idx = business_dates[:20]
    rf = pd.Series(0.0001, index=idx, name="RF")
    mkt = pd.Series(0.0005, index=idx, name="FLAT")
    asset = pd.Series(np.linspace(0.0, 0.01, 20), index=idx, name="AAPL")

    with pytest.raises(ValueError, match="zero excess-return variance"):
        capm_mod.run_capm_regression(
            asset_returns=asset,
            benchmark_returns=mkt,
            rf_period_returns=rf,
            periods_per_year=252,
            annual_rf_mean=0.025,
        )


def test_compute_excess_returns_too_few_observations_raises(
    business_dates: pd.DatetimeIndex,
) -> None:
    idx = business_dates[:2]
    s = pd.Series([0.01, 0.02], index=idx)
    with pytest.raises(ValueError, match="overlapping observations"):
        capm_mod.compute_excess_returns(s, s, s)


def test_run_multi_capm_and_summary_table(
    synthetic_prices: pd.DataFrame,
) -> None:
    returns = synthetic_prices.pct_change().dropna()
    assets = cast(pd.DataFrame, returns[["AAPL", "MSFT"]])
    benchmark = cast(pd.Series, returns["^GSPC"])
    rf = pd.Series(0.00015, index=returns.index, name="RF")
    results = capm_mod.run_multi_capm(
        asset_returns=assets,
        benchmark_returns=benchmark,
        rf_period_returns=rf,
        periods_per_year=252,
        annual_rf_mean=(1.0 + 0.00015) ** 252 - 1.0,
    )
    summary = capm_mod.summarize_capm_results(results)

    assert set(results.keys()) == {"AAPL", "MSFT"}
    assert list(summary["Ticker"]) == ["AAPL", "MSFT"]
    assert "Beta" in summary.columns
    assert "Alpha (Annualized)" in summary.columns


def test_compute_rolling_beta_matches_windowed_ols(
    synthetic_prices: pd.DataFrame,
) -> None:
    returns = synthetic_prices.pct_change().dropna()
    assets = cast(pd.DataFrame, returns[["AAPL", "MSFT"]])
    benchmark = cast(pd.Series, returns["^GSPC"])
    rf = pd.Series(0.00015, index=returns.index, name="RF")
    window = 60

    rolling = capm_mod.compute_rolling_beta(
        asset_returns=assets,
        benchmark_returns=benchmark,
        rf_period_returns=rf,
        window=window,
    )

    # Verify the final rolling beta exactly matches OLS on the last `window` rows
    last_idx = returns.index[-window:]
    y = (returns.loc[last_idx, "AAPL"] - rf.loc[last_idx]).to_numpy()
    x = sm.add_constant((returns.loc[last_idx, "^GSPC"] - rf.loc[last_idx]).to_numpy())
    ols_beta = float(sm.OLS(y, x).fit().params[1])

    assert rolling["AAPL"].iloc[-1] == pytest.approx(ols_beta, rel=1e-9)
    assert rolling.index.name == "Date"


def test_compute_rolling_beta_invalid_window_raises(
    synthetic_prices: pd.DataFrame,
) -> None:
    returns = synthetic_prices.pct_change().dropna()
    aapl_df = cast(pd.DataFrame, returns[["AAPL"]])
    benchmark = cast(pd.Series, returns["^GSPC"])
    rf = pd.Series(0.00015, index=returns.index, name="RF")

    with pytest.raises(ValueError, match="at least"):
        capm_mod.compute_rolling_beta(aapl_df, benchmark, rf, window=3)
    with pytest.raises(ValueError, match="exceeds"):
        capm_mod.compute_rolling_beta(aapl_df, benchmark, rf, window=len(returns) + 10)


def test_compute_sml_data_line_and_spread(
    synthetic_prices: pd.DataFrame,
) -> None:
    returns = synthetic_prices.pct_change().dropna()
    assets = cast(pd.DataFrame, returns[["AAPL", "MSFT"]])
    benchmark = cast(pd.Series, returns["^GSPC"])
    rf = pd.Series(0.00015, index=returns.index, name="RF")
    annual_rf = (1.0 + 0.00015) ** 252 - 1.0

    results = capm_mod.run_multi_capm(
        asset_returns=assets,
        benchmark_returns=benchmark,
        rf_period_returns=rf,
        periods_per_year=252,
        annual_rf_mean=annual_rf,
    )
    sml = capm_mod.compute_sml_data(
        results=results,
        benchmark_returns=benchmark,
        annual_rf_mean=annual_rf,
        periods_per_year=252,
    )

    assert len(sml.line_betas) == len(sml.line_expected_returns) == 50
    assert list(sml.points["ticker"]) == ["AAPL", "MSFT"]
    # Verify SML spread = realized - expected
    np.testing.assert_allclose(
        sml.points["sml_spread"].to_numpy(),
        (
            sml.points["realized_return_annual"] - sml.points["expected_return_annual"]
        ).to_numpy(),
        atol=1e-9,
    )
