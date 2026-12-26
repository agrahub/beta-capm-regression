"""Centralized educational copy, tooltips, warnings, and plain-English interpreters.

Contains zero ``streamlit``, ``plotly``, or ``yfinance`` dependencies so copy can
be unit-tested and reused independently of the presentation layer.
"""

from __future__ import annotations

from beta_capm_regression.capm import SIGNIFICANCE_LEVEL, CAPMResult

APP_SUBTITLE: str = (
    "Explore stock market sensitivity (Beta), risk-adjusted excess return (Alpha), "
    "and statistical diagnostics using OLS CAPM regression."
)

SIDEBAR_TOOLTIPS: dict[str, str] = {
    "tickers": (
        "Enter 1 to 10 Yahoo Finance stock tickers separated by commas "
        "(e.g., AAPL, MSFT, NVDA)."
    ),
    "benchmark": (
        "Market proxy (R_m) for regression. Default is ^GSPC (S&P 500). "
        "Any valid index or ETF ticker works (e.g., SPY, ^JKSE)."
    ),
    "rf_mode": (
        "Auto-fetches the 13-week US Treasury Bill yield (^IRX) as a daily series. "
        "Toggle manual override to enter a custom annualized rate—especially "
        "useful for non-US markets."
    ),
    "frequency": (
        "Daily captures more observations; Weekly or Monthly smooths noise and "
        "reduces time-zone mismatch across international markets."
    ),
    "price_basis": (
        "Adj Close adjusts for dividends and stock splits (recommended for total "
        "return analysis). Close uses raw unadjusted closing prices."
    ),
    "return_type": (
        "Simple returns match standard CAPM linear aggregation. Log returns are "
        "time-additive and often used in quantitative modeling."
    ),
    "missing_data": (
        "'drop' keeps only dates present across every ticker (strict intersection). "
        "'ffill' carries the last known price forward across holidays."
    ),
    "rolling_window": (
        "Number of observations per rolling Beta calculation "
        "(e.g., 126 daily ≈ 6 months, 26 weekly ≈ 6 months, 12 monthly = 1 year)."
    ),
}

LOG_RETURN_CAVEAT: str = (
    "Note: Standard CAPM excess returns are formally defined using **simple** returns "
    "so portfolio returns aggregate linearly. Log returns are provided for consistency "
    "and comparison, but interpret annualized alpha with care."
)

CROSS_MARKET_RF_WARNING: str = (
    "Cross-market heads-up: Auto-fetched risk-free rate **^IRX** is a **US Treasury** "
    "yield, while your benchmark is **{benchmark}**. For non-US indices (e.g., ^JKSE), "
    "consider enabling **Manual Rf override** to match the local currency/rate."
)

SECTION_GUIDES: dict[str, str] = {
    "scatter": (
        "Each dot represents one period's market excess return (x-axis) vs. the "
        "stock's excess return (y-axis). The **slope** of the fitted line is **Beta**, "
        "the **y-intercept** is **Alpha**, and the shaded band is the **95% confidence "
        "interval** around the regression fit."
    ),
    "rolling_beta": (
        "Beta isn't fixed forever—it shifts across earnings cycles and market regimes. "
        "Values above the dashed **1.0** line mean the stock moved more aggressively "
        "than the benchmark over that rolling window."
    ),
    "sml": (
        "The **Security Market Line (SML)** shows the return CAPM *predicts* for each "
        "level of Beta. Stocks plotting **above** the line beat their risk-adjusted "
        "benchmark (positive Alpha); stocks **below** lagged it (negative Alpha)."
    ),
    "diagnostics": (
        "Standard OLS assumes residuals have roughly constant spread "
        "(homoskedasticity), no clear pattern vs. fitted values, and approximate "
        "normality. Financial returns often show fat tails, so treat p-values as "
        "diagnostic guides rather than absolute guarantees."
    ),
}

FORMULA_REFERENCE_MD: str = r"""
**Excess-Return CAPM Regression (OLS):**

$$R_{i,t} - R_{f,t} = \alpha + \beta\,(R_{m,t} - R_{f,t}) + \varepsilon_t$$

- **Risk-Free Rate De-annualization** ($N \in \{252, 52, 12\}$):
  $$r_{f,t} = \left(1 + \frac{y_t}{100}\right)^{1/N} - 1$$
- **Beta ($\beta$):** Slope estimating sensitivity to market excess returns.
- **Jensen's Alpha ($\alpha$):** Intercept measuring excess return beyond CAPM
  prediction.
- **$R^2$:** Share of asset excess-return variance explained by the market
  (systematic risk); $1 - R^2$ is company-specific (idiosyncratic) risk.
- **Security Market Line (SML):**
  $$
  E(R_i) = \bar{R}_{f,\text{ann}}
  + \beta_i\bigl(\bar{R}_{m,\text{ann}} - \bar{R}_{f,\text{ann}}\bigr)
  $$
"""


def cross_market_rf_warning(benchmark: str) -> str | None:
    """Return a non-blocking warning if auto ``^IRX`` is paired with a non-US index."""
    cleaned = benchmark.strip().upper()
    if cleaned in ("^GSPC", "SPY", "VOO", "IVV", "^IXIC", "QQQ", "^DJI"):
        return None
    return CROSS_MARKET_RF_WARNING.format(benchmark=cleaned)


def interpret_beta(result: CAPMResult) -> str:
    """Return a concise plain-English interpretation of Beta and its 95% CI."""
    direction = (
        "amplifies market swings"
        if result.beta > 1.2
        else "moves broadly in line with the market"
        if result.beta >= 0.8
        else "dampens market swings (more defensive)"
    )
    sig_note = (
        "statistically distinct from 0"
        if result.beta_significant
        else "not statistically distinct from 0"
    )
    return (
        f"**{result.ticker}** has a Beta of **{result.beta:.2f}** "
        f"(95% CI: `{result.beta_ci_low:.2f}` to `{result.beta_ci_high:.2f}`), "
        f"classified as **{result.risk_label}**—it {direction} relative to "
        f"`{result.benchmark}`. This slope is {sig_note} "
        f"(p = `{result.beta_p_value:.4f}`)."
    )


def interpret_alpha(
    result: CAPMResult,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> str:
    """Return a plain-English interpretation of annualized Jensen's Alpha."""
    pct = result.alpha_annual * 100.0
    level_pct = int(round(significance_level * 100))
    if result.alpha_p_value < significance_level:
        verdict = (
            f"statistically significant at the {level_pct}% level "
            f"(p = `{result.alpha_p_value:.4f}`)"
        )
    else:
        verdict = (
            f"not statistically distinguishable from zero at the {level_pct}% level "
            f"(p = `{result.alpha_p_value:.4f}`—could be noise)"
        )
    return f"Annualized Jensen's Alpha is **{pct:+.2f}%**, which is {verdict}."


def interpret_r_squared(result: CAPMResult) -> str:
    """Explain R^2 as systematic vs. idiosyncratic variance share."""
    sys_pct = result.r_squared * 100.0
    idio_pct = max(0.0, 100.0 - sys_pct)
    return (
        f"**{sys_pct:.1f}%** of **{result.ticker}**'s excess-return variance is "
        f"explained by `{result.benchmark}` (systematic risk); the remaining "
        f"**{idio_pct:.1f}%** is company-specific (idiosyncratic) variance."
    )


def interpret_jarque_bera(
    result: CAPMResult,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> str:
    """Summarize the Jarque-Bera normality cue on regression residuals."""
    if result.jb_p_value < significance_level:
        return (
            f"Jarque-Bera test rejects normality (JB = `{result.jb_stat:.2f}`, "
            f"p = `{result.jb_p_value:.4f}`), which is common in equity returns due "
            "to fat tails or skewness."
        )
    return (
        f"Jarque-Bera test does not reject normality "
        f"(JB = `{result.jb_stat:.2f}`, p = `{result.jb_p_value:.4f}`), "
        f"consistent with approximately normal residuals."
    )
