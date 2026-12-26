# ADR-0001: Risk-Free Rate Methodology, OLS Backend, and Deployment

- **Status:** Accepted
- **Date:** 2026-12-27
- **Deciders:** Agra Yuda (`agrahub`)

## Context

Three architectural choices govern the mathematical correctness, maintainability, and delivery timeline (1–2 days, \$0 budget) of `beta-capm-regression`:

1. How to obtain and convert the risk-free rate ($R_f$) for excess-return regressions.
2. Which Python statistical backend to use for OLS CAPM regression and residual diagnostics.
3. Which hosting model to use for the interactive Streamlit dashboard at `https://betacap.yudaworks.com`.

## Decisions

### 1. Risk-Free Rate ($R_f$): Time-Varying `^IRX` + Compound De-Annualization + Manual Override

- Auto-fetch `^IRX` (13-week US Treasury Bill yield) via `yfinance` as a daily historical series.
- Divide quoted annualized percentage points by `100.0`, forward-fill across equity trading dates (handling bond-market holidays), and convert to the selected return frequency using compound de-annualization:
  $$r_{f,t} = \left(1 + \frac{y_t}{100}\right)^{1/N} - 1, \quad N \in \{252, 52, 12\}$$
- Provide a manual annualized % override toggle so users analyzing non-US benchmarks (e.g., `^JKSE`) or offline scenarios can substitute an appropriate local risk-free rate.
- Show a non-blocking warning when $R_m \neq \text{\textasciicircum GSPC}$ while auto `^IRX` is active, and fall back cleanly to manual `0.0%` with a warning banner if `^IRX` retrieval fails.

### 2. OLS Regression Backend: `statsmodels.api.OLS`

- Use `statsmodels.api.OLS` (and `statsmodels.stats.stattools.jarque_bera` for residual normality cues) strictly inside `src/beta_capm_regression/capm.py`.
- Avoid adding a separate direct `scipy` dependency since `statsmodels` already provides the required statistical tests and pulls `scipy` transitively.

### 3. Deployment: Streamlit Community Cloud + Cloudflare Custom Domain

- Host the Python/Streamlit runtime on Streamlit Community Cloud (free tier) connected to GitHub (`beta-capm-regression`), routed through Cloudflare at `https://betacap.yudaworks.com`.
- Declare `requires-python = ">=3.12"` in `pyproject.toml` to keep local Python 3.14 development compatible with cloud binary wheels for `statsmodels`.

## Consequences

- **Positive:** Economically accurate excess returns across changing rate regimes; verifiable, industry-standard OLS diagnostics; clean 1–2 day deployment path with zero hosting cost.
- **Trade-offs:** Auto-fetched `^IRX` introduces a secondary `yfinance` network dependency (mitigated by `@st.cache_data(ttl=3600)` and manual override fallback) and is US-centric (mitigated by cross-market warning).

## Alternatives Considered

- **Constant latest-rate snapshot for $R_f$:** Simpler, but distorts historical excess returns across periods with sharp rate changes.
- **Linear de-annualization ($y / N$):** Close at daily frequency, less exact at weekly/monthly compounding.
- **Manual closed-form NumPy OLS:** Lighter dependency footprint, but higher risk of subtle bugs when computing SE, t-stats, p-values, CIs, and Jarque-Bera diagnostics.
- **`stlite` (Pyodide) on Cloudflare Pages:** Risks Wasm/CORS friction with `yfinance` and `statsmodels` within the 1–2 day timeline.
