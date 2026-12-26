# Methodology & Mathematical Reference

This document details the exact formulas, data-alignment rules, statistical assumptions, and known limitations implemented in **Beta & CAPM Regression** (`beta-capm-regression`).

---

## 1. Data Ingestion & Alignment (`data.py`)

### 1.1 Price Basis & Resampling

- **Price Basis:** User-selectable `Adj Close` (default; adjusts for dividends and splits) or raw `Close`.
- **Resampling:**
  - Daily (`D`): original trading-day observations.
  - Weekly (`W`): Friday close (`W-FRI`, `.last()`).
  - Monthly (`M`): month-end close (`ME`, `.last()`).
- **Annualization Factors ($N$):** `252` (Daily), `52` (Weekly), `12` (Monthly).

### 1.2 Missing-Data Alignment

- **`drop` (default):** Retains only dates present across every requested stock ticker and the benchmark (strict inner intersection).
- **`ffill`:** Forward-fills missing observations onto the union of trading dates, then drops any leading rows that remain `NaN`.

All return series follow the standardized `(Date index, ticker columns)` contract with a sorted, timezone-naive `DatetimeIndex` named `Date`.

### 1.3 Period Returns

- **Simple return (default):**
  $$r_t = \frac{P_t}{P_{t-1}} - 1$$
- **Log return:**
  $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$
  Requires strictly positive prices.

> **CAPM Note:** Formally, CAPM excess returns are defined using **simple** returns so portfolio and market excess returns aggregate linearly. Log returns are supported for consistency and comparison across quantitative tools.

---

## 2. Risk-Free Rate ($R_f$) Conversion (`data.py`)

Yahoo Finance quotes `^IRX` (13-week US Treasury Bill yield) in **annualized percentage points** (e.g., `4.5` represents `4.5%`).

1. Divide by `100.0` to obtain decimal annualized yield $y_t$.
2. Align onto the equity trading calendar via forward-fill (handling bond-market holidays), with backfill only if leading equity dates precede the first yield print.
3. Convert to per-period rate using **compound de-annualization**:
   $$r_{f,t} = \left(1 + y_t\right)^{1/N} - 1, \quad N \in \{252, 52, 12\}$$

- **Manual Override:** When enabled, a constant user-supplied annualized rate supersedes auto-fetched `^IRX`.
- **Fetch Failure Fallback:** If `^IRX` retrieval fails, the app falls back to `0.0%` annualized and displays a warning banner.
- **Cross-Market Caution:** Because `^IRX` is a US Treasury yield, non-US benchmarks (e.g., `^JKSE`) trigger a non-blocking warning encouraging manual $R_f$ override.

---

## 3. Excess-Return OLS Regression (`capm.py`)

For each stock $i$ and market benchmark $m$, excess returns are defined on common non-`NaN` dates:

$$x_t = R_{m,t} - R_{f,t}, \qquad y_t = R_{i,t} - R_{f,t}$$

The model is estimated using **Ordinary Least Squares (OLS)** via `statsmodels.api.OLS`:

$$y_t = \alpha + \beta\,x_t + \varepsilon_t$$

### 3.1 Key Outputs

| Metric | Definition / Formula | Interpretation |
| --- | --- | --- |
| **Beta ($\hat{\beta}$)** | Regression slope | Sensitivity of asset excess return to a 1-unit move in market excess return. |
| **Risk Label** | $\beta < 0.8$ (*Defensive*), $0.8 \le \beta \le 1.2$ (*Market-Like*), $\beta > 1.2$ (*Aggressive*) | Quick qualitative heuristic relative to market beta `1.0`. |
| **Jensen's Alpha ($\hat{\alpha}$)** | Regression intercept (period & annualized) | Excess return above or below CAPM prediction. |
| **Annualized Alpha** | $(1 + \hat{\alpha})^N - 1$ (simple) or $\hat{\alpha} \cdot N$ (log) | Standardized yearly outperformance/underperformance. |
| **$R^2$ / Adjusted $R^2$** | Fraction of variance explained by $x_t$ | Systematic risk share; $1 - R^2$ represents idiosyncratic (company-specific) risk share. |
| **SE, t-stat, p-value, 95% CI** | Exact OLS inference from `statsmodels` | Tests $H_0: \alpha = 0$ and $H_0: \beta = 0$ at $\alpha_{\text{sig}} = 0.05$. |
| **Residual Volatility ($\sigma_\varepsilon$)** | $\sqrt{\text{MSE}_{\text{resid}}}$ (period); $\sigma_\varepsilon \sqrt{N}$ (annualized) | Idiosyncratic risk not explained by the benchmark. |

### 3.2 Regression Confidence Band (`charts.py`)

The shaded 95% confidence band around the fitted OLS line represents uncertainty in the **mean** regression line at market excess return $x$:

$$\text{SE}(\hat{y}(x)) = s_\varepsilon \sqrt{\frac{1}{n} + \frac{(x - \bar{x})^2}{\sum_{j=1}^{n}(x_j - \bar{x})^2}}, \qquad \hat{y}(x) \pm t_{n-2,\,0.975}\,\text{SE}(\hat{y}(x))$$

---

## 4. Rolling Beta (`capm.py`)

Rolling Beta tracks how market sensitivity evolves across regimes over a window of $w$ observations (defaults: `126` Daily, `26` Weekly, `12` Monthly):

$$\hat{\beta}_{t}(w) = \frac{\operatorname{Cov}(R_i - R_f,\; R_m - R_f)_w}{\operatorname{Var}(R_m - R_f)_w}$$

Computed using sample covariance and variance (`ddof=1`), which is algebraically identical to fitting an OLS slope on each trailing window. Windows with zero benchmark variance are masked as `NaN`.

---

## 5. Security Market Line (SML) (`capm.py`)

The theoretical SML over the selected sample window is plotted as:

$$E(R_i) = \bar{R}_{f,\text{ann}} + \beta_i\bigl(\bar{R}_{m,\text{ann}} - \bar{R}_{f,\text{ann}}\bigr)$$

- Each asset is plotted at $(\hat{\beta}_i,\; \bar{R}_{i,\text{ann}})$, where $\bar{R}_{i,\text{ann}}$ is the annualized sample mean return.
- Vertical distance above or below the line (`sml_spread = realized - expected`) visually reflects Jensen's Alpha.

---

## 6. Residual Diagnostics (`capm.py` & `charts.py`)

Standard OLS inference assumes residuals $\hat{\varepsilon}_t = y_t - \hat{y}_t$ are independent, homoskedastic (constant variance), and approximately normally distributed:

1. **Residuals vs. Fitted Scatter:** Inspect for curvature (non-linearity) or funneling (heteroskedasticity).
2. **Residual Histogram:** Inspect symmetry and tail heaviness around zero.
3. **Jarque-Bera Test:** Computed via `statsmodels.stats.stattools.jarque_bera` testing $H_0$: skewness = 0 and excess kurtosis = 0. Rejection ($p < 0.05$) is common in equity returns due to fat tails.

---

## 7. Known Limitations

- **Backward-Looking Estimates:** Historical $\hat{\beta}$ and $\hat{\alpha}$ depend heavily on the chosen lookback window, benchmark, and return frequency.
- **OLS Assumptions:** Equity returns frequently exhibit volatility clustering and fat tails; robust standard errors (HC3 / Newey-West) are planned for v2.
- **Time-Zone Mismatch:** Daily regressions comparing non-US equities against US benchmarks (e.g., `^GSPC`) can understate $\beta$ due to non-overlapping trading hours; weekly or monthly frequency mitigates this effect.
- **Single-Factor Model:** CAPM captures only market risk; multi-factor models (e.g., Fama-French) are outside v1 scope.
- **Not Investment Advice:** Outputs are strictly educational and analytical.

---

## 8. References

1. Sharpe, W. F. (1964). *Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk.* The Journal of Finance, 19(3), 425–442.
2. `statsmodels` OLS Regression Documentation — https://www.statsmodels.org/stable/regression.html
3. `yfinance` Documentation — https://ranaroussi.github.io/yfinance/
