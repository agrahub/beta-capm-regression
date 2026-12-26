"""Pure OLS CAPM regression, rolling beta, SML, and residual diagnostics engine.

Contains zero ``streamlit``, ``plotly``, or ``yfinance`` dependencies.
Uses ``statsmodels.api.OLS`` and ``statsmodels.stats.stattools.jarque_bera``
for verifiable, industry-standard regression statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import jarque_bera

from beta_capm_regression.data import Frequency, ReturnType

RiskLabel = Literal["Defensive", "Market-Like", "Aggressive"]

SIGNIFICANCE_LEVEL: float = 0.05
DEFENSIVE_UPPER: float = 0.8
AGGRESSIVE_LOWER: float = 1.2
MIN_OLS_OBS: int = 3
MIN_ROLLING_WINDOW: int = 5

DEFAULT_ROLLING_WINDOWS: dict[Frequency, int] = {
    "D": 126,
    "W": 26,
    "M": 12,
}


@dataclass(frozen=True)
class CAPMResult:
    """Immutable OLS CAPM regression outputs for a single asset vs. benchmark."""

    ticker: str
    benchmark: str
    n_obs: int
    periods_per_year: int
    return_type: ReturnType
    beta: float
    beta_se: float
    beta_t_stat: float
    beta_p_value: float
    beta_ci_low: float
    beta_ci_high: float
    beta_significant: bool
    risk_label: RiskLabel
    alpha_period: float
    alpha_annual: float
    alpha_se: float
    alpha_t_stat: float
    alpha_p_value: float
    alpha_ci_low: float
    alpha_ci_high: float
    alpha_significant: bool
    r_squared: float
    adj_r_squared: float
    residual_vol_period: float
    residual_vol_annual: float
    realized_return_annual: float
    expected_return_capm_annual: float
    jb_stat: float
    jb_p_value: float
    asset_excess: pd.Series
    market_excess: pd.Series
    fitted_values: pd.Series
    residuals: pd.Series


@dataclass(frozen=True)
class SMLData:
    """Theoretical Security Market Line coordinates and realized asset points."""

    line_betas: np.ndarray
    line_expected_returns: np.ndarray
    points: pd.DataFrame
    annual_rf: float
    annual_market_return: float
    market_risk_premium: float


def classify_beta(beta: float) -> RiskLabel:
    """Classify an asset's beta into a beginner-friendly risk label.

    Bands:
        - ``beta < 0.8`` -> ``"Defensive"``
        - ``0.8 <= beta <= 1.2`` -> ``"Market-Like"``
        - ``beta > 1.2`` -> ``"Aggressive"``
    """
    if beta < DEFENSIVE_UPPER:
        return "Defensive"
    if beta <= AGGRESSIVE_LOWER:
        return "Market-Like"
    return "Aggressive"


def annualize_return(
    period_return: float,
    periods_per_year: int,
    return_type: ReturnType = "simple",
) -> float:
    """Annualize a per-period decimal return using simple or log convention."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be strictly positive.")
    if return_type == "log":
        return float(period_return * periods_per_year)
    return float((1.0 + period_return) ** periods_per_year - 1.0)


def compute_excess_returns(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_period_returns: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Align asset, benchmark, and period Rf series and return excess returns.

    Returns:
        Tuple of ``(asset_excess, market_excess)`` aligned on common non-NaN dates.

    Raises:
        ValueError: If fewer than ``MIN_OLS_OBS`` overlapping observations remain.
    """
    combined = pd.concat(
        [
            asset_returns.rename("asset"),
            benchmark_returns.rename("market"),
            rf_period_returns.rename("rf"),
        ],
        axis=1,
    ).dropna()

    if len(combined) < MIN_OLS_OBS:
        raise ValueError(
            f"At least {MIN_OLS_OBS} overlapping observations are required for "
            f"CAPM regression (got {len(combined)})."
        )

    asset_excess = cast(pd.Series, combined["asset"] - combined["rf"])
    asset_excess.name = asset_returns.name or "asset"
    market_excess = cast(pd.Series, combined["market"] - combined["rf"])
    market_excess.name = benchmark_returns.name or "market"
    return asset_excess, market_excess


def run_capm_regression(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_period_returns: pd.Series,
    periods_per_year: int,
    annual_rf_mean: float,
    return_type: ReturnType = "simple",
    ticker: str | None = None,
    benchmark: str | None = None,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> CAPMResult:
    """Fit OLS CAPM regression on excess returns for one asset vs. benchmark.

    Model:
        ``R_i - R_f = alpha + beta * (R_m - R_f) + epsilon``

    Raises:
        ValueError: On insufficient observations or zero-variance market excess returns.
    """
    asset_name = str(ticker or asset_returns.name or "ASSET")
    bench_name = str(benchmark or benchmark_returns.name or "BENCHMARK")

    asset_excess, market_excess = compute_excess_returns(
        asset_returns=asset_returns,
        benchmark_returns=benchmark_returns,
        rf_period_returns=rf_period_returns,
    )

    if float(np.std(market_excess.to_numpy(dtype=float), ddof=1)) == 0.0:
        raise ValueError(
            f"Benchmark '{bench_name}' has zero excess-return variance; "
            "cannot estimate beta."
        )

    exog = sm.add_constant(market_excess.rename("market_excess"), prepend=True)
    model = sm.OLS(asset_excess.astype(float), exog.astype(float)).fit()

    alpha_period = float(model.params["const"])
    beta = float(model.params["market_excess"])

    alpha_se = float(model.bse["const"])
    beta_se = float(model.bse["market_excess"])

    alpha_t = float(model.tvalues["const"])
    beta_t = float(model.tvalues["market_excess"])

    alpha_p = float(model.pvalues["const"])
    beta_p = float(model.pvalues["market_excess"])

    conf_int = model.conf_int(alpha=significance_level)
    alpha_ci_low = float(conf_int.loc["const", 0])
    alpha_ci_high = float(conf_int.loc["const", 1])
    beta_ci_low = float(conf_int.loc["market_excess", 0])
    beta_ci_high = float(conf_int.loc["market_excess", 1])

    residuals = pd.Series(model.resid, index=asset_excess.index, name="residuals")
    fitted_values = pd.Series(
        model.fittedvalues, index=asset_excess.index, name="fitted"
    )

    # Sample residual volatility with ddof=2 (intercept + slope estimated)
    res_vol_period = float(np.sqrt(model.mse_resid))
    res_vol_annual = float(res_vol_period * np.sqrt(periods_per_year))

    # Annualize realized asset & market returns over the aligned sample
    aligned_asset = asset_returns.reindex(asset_excess.index)
    aligned_market = benchmark_returns.reindex(asset_excess.index)
    realized_ann = annualize_return(
        float(aligned_asset.mean()), periods_per_year, return_type
    )
    market_ann = annualize_return(
        float(aligned_market.mean()), periods_per_year, return_type
    )
    expected_capm_ann = annual_rf_mean + beta * (market_ann - annual_rf_mean)

    jb_result = jarque_bera(residuals.to_numpy(dtype=float))
    jb_stat = float(jb_result[0])
    jb_p_value = float(jb_result[1])

    return CAPMResult(
        ticker=asset_name,
        benchmark=bench_name,
        n_obs=int(model.nobs),
        periods_per_year=periods_per_year,
        return_type=return_type,
        beta=beta,
        beta_se=beta_se,
        beta_t_stat=beta_t,
        beta_p_value=beta_p,
        beta_ci_low=beta_ci_low,
        beta_ci_high=beta_ci_high,
        beta_significant=bool(beta_p < significance_level),
        risk_label=classify_beta(beta),
        alpha_period=alpha_period,
        alpha_annual=annualize_return(alpha_period, periods_per_year, return_type),
        alpha_se=alpha_se,
        alpha_t_stat=alpha_t,
        alpha_p_value=alpha_p,
        alpha_ci_low=alpha_ci_low,
        alpha_ci_high=alpha_ci_high,
        alpha_significant=bool(alpha_p < significance_level),
        r_squared=float(model.rsquared),
        adj_r_squared=float(model.rsquared_adj),
        residual_vol_period=res_vol_period,
        residual_vol_annual=res_vol_annual,
        realized_return_annual=realized_ann,
        expected_return_capm_annual=float(expected_capm_ann),
        jb_stat=jb_stat,
        jb_p_value=jb_p_value,
        asset_excess=asset_excess,
        market_excess=market_excess,
        fitted_values=fitted_values,
        residuals=residuals,
    )


def run_multi_capm(
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    rf_period_returns: pd.Series,
    periods_per_year: int,
    annual_rf_mean: float,
    return_type: ReturnType = "simple",
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> dict[str, CAPMResult]:
    """Run CAPM OLS regressions for every ticker column in ``asset_returns``."""
    results: dict[str, CAPMResult] = {}
    for col in asset_returns.columns:
        ticker = str(col)
        results[ticker] = run_capm_regression(
            asset_returns=cast(pd.Series, asset_returns[col]),
            benchmark_returns=benchmark_returns,
            rf_period_returns=rf_period_returns,
            periods_per_year=periods_per_year,
            annual_rf_mean=annual_rf_mean,
            return_type=return_type,
            ticker=ticker,
            benchmark=str(benchmark_returns.name or "BENCHMARK"),
            significance_level=significance_level,
        )
    return results


def summarize_capm_results(results: dict[str, CAPMResult]) -> pd.DataFrame:
    """Convert a mapping of ``CAPMResult`` objects into a clean summary DataFrame."""
    rows = [
        {
            "Ticker": res.ticker,
            "Beta": res.beta,
            "Beta 95% CI Low": res.beta_ci_low,
            "Beta 95% CI High": res.beta_ci_high,
            "Risk Label": res.risk_label,
            "Alpha (Period)": res.alpha_period,
            "Alpha (Annualized)": res.alpha_annual,
            "Alpha p-value": res.alpha_p_value,
            "Alpha Sig (5%)": res.alpha_significant,
            "Beta p-value": res.beta_p_value,
            "R^2": res.r_squared,
            "Adj R^2": res.adj_r_squared,
            "Residual Vol (Ann.)": res.residual_vol_annual,
            "Realized Return (Ann.)": res.realized_return_annual,
            "CAPM Expected (Ann.)": res.expected_return_capm_annual,
            "Observations": res.n_obs,
        }
        for res in results.values()
    ]
    return pd.DataFrame(rows)


def compute_rolling_beta(
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    rf_period_returns: pd.Series,
    window: int,
) -> pd.DataFrame:
    """Compute vectorized rolling OLS beta:
    ``Cov(R_i - R_f, R_m - R_f) / Var(R_m - R_f)``.

    Args:
        asset_returns: DataFrame indexed by ``Date`` with ticker columns.
        benchmark_returns: Benchmark return series aligned by ``Date``.
        rf_period_returns: Period risk-free return series aligned by ``Date``.
        window: Rolling window length in observations (``>= MIN_ROLLING_WINDOW``).

    Returns:
        DataFrame of rolling beta estimates indexed by ``Date``.

    Raises:
        ValueError: If ``window`` is below ``MIN_ROLLING_WINDOW`` or exceeds
            the number of aligned observations.
    """
    if window < MIN_ROLLING_WINDOW:
        raise ValueError(
            f"Rolling window must be at least {MIN_ROLLING_WINDOW} observations "
            f"(got {window})."
        )

    aligned = pd.concat(
        [
            asset_returns,
            benchmark_returns.rename("__mkt__"),
            rf_period_returns.rename("__rf__"),
        ],
        axis=1,
    ).dropna()

    if window > len(aligned):
        raise ValueError(
            f"Rolling window ({window}) exceeds available aligned observations "
            f"({len(aligned)}). Reduce the window or widen the date range."
        )

    market_excess = aligned["__mkt__"] - aligned["__rf__"]
    rolling_var = market_excess.rolling(window=window).var(ddof=1)
    # Guard against flat benchmark windows causing division by zero
    rolling_var = pd.Series(
        market_excess.rolling(window=window).var(ddof=1),
        index=aligned.index,
    ).replace(0.0, np.nan)

    rolling_betas: dict[str, pd.Series] = {}
    for col in asset_returns.columns:
        asset_excess = aligned[col] - aligned["__rf__"]
        rolling_cov = asset_excess.rolling(window=window).cov(market_excess, ddof=1)
        rolling_betas[str(col)] = cast(pd.Series, rolling_cov / rolling_var)

    result = pd.DataFrame(rolling_betas, index=aligned.index).dropna(how="all")
    result.index.name = "Date"
    return result


def compute_sml_data(
    results: dict[str, CAPMResult],
    benchmark_returns: pd.Series,
    annual_rf_mean: float,
    periods_per_year: int,
    return_type: ReturnType = "simple",
) -> SMLData:
    """Compute theoretical Security Market Line and realized asset points.

    The SML uses sample annualized benchmark return and mean annualized Rf:
        ``E(R_i) = R_f + beta_i * (R_m - R_f)``
    """
    if not results:
        raise ValueError("At least one CAPMResult is required to build SML data.")

    annual_market_return = annualize_return(
        float(benchmark_returns.dropna().mean()),
        periods_per_year=periods_per_year,
        return_type=return_type,
    )
    market_risk_premium = annual_market_return - annual_rf_mean

    betas = [res.beta for res in results.values()]
    x_min = min(0.0, min(betas) - 0.2)
    x_max = max(1.5, max(betas) + 0.2)
    line_betas = np.linspace(x_min, x_max, 50)
    line_expected_returns = annual_rf_mean + line_betas * market_risk_premium

    points = pd.DataFrame(
        [
            {
                "ticker": res.ticker,
                "beta": res.beta,
                "realized_return_annual": res.realized_return_annual,
                "expected_return_annual": annual_rf_mean
                + res.beta * market_risk_premium,
                "sml_spread": res.realized_return_annual
                - (annual_rf_mean + res.beta * market_risk_premium),
                "risk_label": res.risk_label,
            }
            for res in results.values()
        ]
    )

    return SMLData(
        line_betas=line_betas,
        line_expected_returns=line_expected_returns,
        points=points,
        annual_rf=annual_rf_mean,
        annual_market_return=annual_market_return,
        market_risk_premium=market_risk_premium,
    )
