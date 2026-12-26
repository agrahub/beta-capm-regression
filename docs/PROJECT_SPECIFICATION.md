# PROJECT SPECIFICATION DOCUMENT (PSD)

> **Document purpose:** Define the project's purpose, requirements, scope, design, implementation approach, and verification criteria in a centralized document.
>
> **Standard reference:** ISO/IEC/IEEE 29148:2018 — Requirements Engineering.
>
> **Document status:** Completed

---

## Document Control

| Attribute        | Details                                         |
| ---------------- | ----------------------------------------------- |
| Project Name     | Beta & CAPM Regression                          |
| Project ID       | PRJ-003                                         |
| Document Version | 1.0.0                                           |
| Document Status  | Completed                                       |
| Author           | Agra Yuda                                       |
| Created Date     | 2026-12-27                                      |
| Last Updated     | 2026-12-27                                      |
| Project Type     | Software (Python Library + Web Application)     |
| Repository       | https://github.com/agrahub/beta-capm-regression |
| License          | MIT                                             |

---

# 1. Project Overview

## 1.1. Project Description

Beta & CAPM Regression is a standalone, modular Python calculation library decoupled from an interactive Streamlit + Plotly web dashboard. It retrieves historical stock prices, a configurable market benchmark ($R_m$, default `^GSPC`), and a risk-free rate proxy ($R_f$, auto-fetched time-varying `^IRX` via `yfinance` with manual annualized % override) to run OLS CAPM regressions on excess returns. It estimates and visualizes Beta ($\beta$), Jensen's Alpha ($\alpha$), $R^2$, statistical significance, rolling Beta, the Security Market Line (SML), and residual diagnostics—using the standardized `(Date index, ticker columns)` returns-table convention so it can later plug into an aggregate portfolio/risk dashboard.

## 1.2. Background & Motivation

Built as the third standalone quantitative finance portfolio project (following _Returns Volatility Dashboard_ and _Correlation Heatmap_), aimed at deepening both Quant Developer engineering discipline and Quant Research intuition. The UI is designed to satisfy two audiences simultaneously: technical depth for hiring managers and clear, plain-English interpretation for beginners.

## 1.3. Problem Statement

Volatility metrics show how much a stock moves on its own, and correlation shows how stocks move together, but neither isolates sensitivity to broad market risk ($\beta$) or whether realized returns compensate for that risk ($\alpha$). Retail tools commonly display a single opaque "Beta" figure with no visibility into lookback window, return frequency, benchmark, risk-free rate, or statistical reliability.

## 1.4. Objectives

- Master CAPM excess-return OLS regression mechanics ($\beta$, $\alpha$, $R^2$, Adjusted $R^2$, confidence intervals, t-stat/p-value, rolling Beta, SML, and residual assumptions).
- Retrieve, align, and clean equity prices, benchmark data ($R_m$), and risk-free rate series ($R_f$) via `yfinance` using a standardized `(Date index, ticker columns)` returns contract.
- Build a reusable, UI-free Python calculation library powered by `statsmodels` OLS.
- Deploy a polished, beginner-friendly Streamlit + Plotly dashboard at `https://betacap.yudaworks.com` with built-in educational copy (`explanations.py`).
- Achieve `>85%` automated `pytest` coverage on calculation modules with zero live network calls in unit tests, and publish `docs/methodology.md`.

## 1.5. Expected Outcomes

- Standalone GitHub repository (`beta-capm-regression`).
- Modular Python package (`src/beta_capm_regression/`) + `pytest` suite (`>85%` coverage).
- Live Streamlit Community Cloud dashboard behind Cloudflare at `https://betacap.yudaworks.com`.
- Complete documentation set (`README.md`, `PSD`, `PCS`, `AGENTS.md`, `ADR-0001`, and `docs/methodology.md` authored during implementation).

---

# 2. Scope & Boundaries

## 2.1. Project Scope

### In Scope (v1)

- Multi-ticker stock input (**1–10** tickers; defaults: `AAPL`, `MSFT`, `NVDA`, `JPM`, `XOM`) alongside an editable benchmark $R_m$ (default: `^GSPC`).
- Risk-free rate $R_f$: **auto-fetched via `yfinance`** (`^IRX`, time-varying daily series, divided by `100` and converted via compound de-annualization $(1 + y)^{1/N} - 1$), with a **manual annualized % override** toggle.
- Non-blocking cross-market warning when $R_m \neq \text{\textasciicircum GSPC}$ while auto `^IRX` is active.
- Configurable data parameters:
  - **Start / End Date selector** (default: 3-year lookback ending today).
  - **Frequency dropdown:** `Daily` (default), `Weekly`, `Monthly`.
  - **Price basis radio:** `Adj Close` (default) vs. `Close`.
  - **Return type radio:** `Simple` (default) vs. `Log` (with brief CAPM caveat for log returns).
  - **Missing-data alignment radio:** `drop` (default, inner intersection) vs. `ffill` (union with forward-fill).
- **Excess-Return Scatter Plot:** Interactive Plotly scatter of $(R_i - R_f)$ vs. $(R_m - R_f)$ with fitted OLS line, 95% confidence band, regression equation annotation, and hover tooltips.
- **KPI Summary & Statistical Table:**
  - $\beta$ with 95% CI and plain-English risk label: **Defensive** (`β < 0.8`), **Market-Like** (`0.8 ≤ β ≤ 1.2`), **Aggressive** (`β > 1.2`).
  - Period and annualized Jensen's $\alpha$, $R^2$ and Adjusted $R^2$, standard error, t-stat & p-value (for both $\alpha$ and $\beta$), significance flag (5% level), residual volatility ($\sigma_\varepsilon$), and CAPM-implied expected return.
  - Side-by-side comparison table for multi-ticker baskets.
- **Rolling Beta Over Time:** Interactive Plotly line chart with adjustable window (defaults: `126` Daily, `26` Weekly, `12` Monthly), reference line at $\beta = 1.0$, and optional full-sample $\beta$ baseline.
- **Security Market Line (SML) Chart:** Plots annualized realized total return vs. estimated $\beta$ against the theoretical line $E(R_i) = R_f + \beta_i (R_m - R_f)$ computed over the sample window.
- **Residual Diagnostics Tab:** Residuals vs. fitted values scatter, residual histogram, and Jarque-Bera normality cue (`statsmodels.stats.stattools.jarque_bera`).
- **In-App Educational Copy (`explanations.py`):** Tooltips, plain-English callouts, statistical-significance badges, and an expandable math reference.
- **Caching:** `@st.cache_data(ttl=3600)` for `yfinance` fetches.

### Out of Scope (v1)

- Multi-factor models (Fama-French 3/5-factor, Carhart 4-factor, APT).
- Upside vs. Downside Beta (bull/bear regime splits), Blume-adjusted Beta, and Vasicek shrinkage Beta (v2 backlog).
- Robust standard errors (HC3 / Newey-West HAC) (v2 backlog).
- CSV summary exports and downloadable chart snapshots (v2 backlog).
- Portfolio optimization, automated/live trading, investment advice, or buy/sell signals.
- Machine learning models or predictive return forecasting.
- Non-equity asset classes (index/ETF/yield tickers permitted solely for $R_m$ and $R_f$).
- Bundling into previous repositories or extracting a shared cross-project core library.

## 2.2. Intended Users / Stakeholders

| Stakeholder                            | Role                      | Expectations / Interests                                                                             |
| -------------------------------------- | ------------------------- | ---------------------------------------------------------------------------------------------------- |
| Agra Yuda                              | Project Owner / Developer | Master CAPM/OLS mechanics and ship a polished, well-tested portfolio app in 1–2 days.                |
| Technical Recruiters / Hiring Managers | Primary Evaluator         | Clean modular architecture, statistical rigor, `>85%` test coverage, live demo URL, thoughtful docs. |
| Quant Beginners / Retail Investors     | Secondary User            | Intuitive visuals, plain-English explanations of risk/alpha/significance, transparent assumptions.   |

## 2.3. Use Cases / Applications

- **Single-Stock CAPM Deep Dive:** Inspect a stock's excess-return regression line, $\beta$ confidence interval, $\alpha$ significance, and residual behavior.
- **Multi-Ticker Comparison & SML:** Compare 2–10 stocks side by side against `^GSPC` (or another index) to distinguish Aggressive, Market-Like, and Defensive holdings.
- **Rolling Stability Check:** Examine whether a stock's $\beta$ stays stable or shifts across market regimes.
- **Programmatic Reuse:** Import `data.py` and `capm.py` directly in Python scripts/notebooks without Streamlit.

---

# 3. Requirements Specification

## 3.1. Functional Requirements

| ID     | Requirement                                                                                                                                                                                                                                                                                                                                                | Priority | Verification Method |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------- |
| FR-001 | The system shall fetch historical OHLCV data for 1–10 user-selected stock tickers (default: `AAPL, MSFT, NVDA, JPM, XOM`) and a configurable benchmark $R_m$ (default: `^GSPC`) via `yfinance` for a configurable Start/End Date (default: 3-year lookback ending today).                                                                                  | High     | Test                |
| FR-002 | The system shall auto-fetch the risk-free rate proxy `^IRX` via `yfinance` as a daily series, divide quoted percentage points by `100`, forward-fill across equity trading dates, and de-annualize via $(1 + y)^{1/N} - 1$ where $N \in \{252, 52, 12\}$.                                                                                                  | High     | Test                |
| FR-003 | The system shall provide a manual annualized $R_f$ (%) override toggle that supersedes auto-fetched `^IRX` and shall gracefully fall back to manual `0.0%` with a warning banner if `^IRX` retrieval fails.                                                                                                                                                | High     | Test                |
| FR-004 | The system shall display a non-blocking warning whenever $R_m \neq \text{\textasciicircum GSPC}$ while auto-fetched `^IRX` is active.                                                                                                                                                                                                                      | Medium   | Inspection          |
| FR-005 | The system shall allow selecting Frequency (`Daily` default, `Weekly`, `Monthly`), Price Basis (`Adj Close` default, `Close`), Return Type (`Simple` default, `Log`), and Missing-Data Alignment (`drop` default, `ffill`).                                                                                                                                | High     | Test                |
| FR-006 | The system shall return aligned returns in a standardized `DataFrame` with a sorted `DatetimeIndex` named `Date` and one numeric column per ticker.                                                                                                                                                                                                        | High     | Test                |
| FR-007 | The system shall compute excess returns ($R_i - R_f$, $R_m - R_f$) and run `statsmodels` OLS regression to output $\beta$, 95% CI, period and annualized $\alpha$, $R^2$, Adj $R^2$, standard error, t-stat, p-value (for both $\alpha$ and $\beta$), 5% significance flags, residual volatility ($\sigma_\varepsilon$), and CAPM-implied expected return. | High     | Test                |
| FR-008 | The system shall classify each ticker's risk profile as **Defensive** (`β < 0.8`), **Market-Like** (`0.8 ≤ β ≤ 1.2`), or **Aggressive** (`β > 1.2`).                                                                                                                                                                                                       | Medium   | Test                |
| FR-009 | The system shall compute rolling $\beta$ over a user-configurable window in observations (defaults: `126` Daily, `26` Weekly, `12` Monthly) and handle insufficient observations gracefully.                                                                                                                                                               | High     | Test                |
| FR-010 | The system shall compute theoretical Security Market Line (SML) coordinates using sample annualized $R_m$ and average annualized $R_f$, paired with each ticker's annualized realized total return.                                                                                                                                                        | High     | Test                |
| FR-011 | The system shall compute regression residuals, fitted values, and Jarque-Bera normality test statistics (statistic and p-value) via `statsmodels`.                                                                                                                                                                                                         | Medium   | Test                |
| FR-012 | The dashboard shall render interactive Plotly charts for: (a) excess-return scatter with OLS line & 95% CI band, (b) rolling $\beta$ with $\beta = 1.0$ line, (c) SML chart, and (d) residual diagnostics (residuals vs. fitted + histogram).                                                                                                              | High     | Inspection          |
| FR-013 | The dashboard shall provide concise in-app educational explanations (`explanations.py`), statistical-significance cues, log-return caveat, and an expandable formula reference.                                                                                                                                                                            | High     | Inspection          |
| FR-014 | The system shall gracefully handle invalid tickers, empty date ranges, `< 1` or `> 10` tickers, zero-variance benchmark series, and `yfinance` errors with clear user-facing messages instead of raw tracebacks, and cache fetches with `@st.cache_data(ttl=3600)`.                                                                                        | High     | Test                |

## 3.2. Non-Functional Requirements

| ID      | Category                  | Requirement                                                                                                                                                                                      | Verification Method |
| ------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------- |
| NFR-001 | Maintainability           | Core modules (`data.py`, `capm.py`, `explanations.py`) shall contain zero `streamlit` or `plotly` imports.                                                                                       | Inspection          |
| NFR-002 | Accuracy                  | Returns, $R_f$ de-annualization, OLS estimates ($\alpha$, $\beta$, SE, $R^2$, p-value, CI), rolling $\beta$, SML, and residual stats shall match independent references within `1e-9` tolerance. | Test                |
| NFR-003 | Quality / Coverage        | Automated `pytest` suite shall achieve `>85%` line coverage on `src/beta_capm_regression/` calculation modules with zero live network calls.                                                     | Test                |
| NFR-004 | Code Quality              | Codebase shall comply with PEP 8, pass `ruff check`, `ruff format --check`, and `pyright`, enforced via mandatory `pre-commit` hooks.                                                            | Inspection          |
| NFR-005 | Performance               | Parameter toggles (return type, manual $R_f$, rolling window) shall recalculate from cached price data without redundant network requests.                                                       | Inspection          |
| NFR-006 | Cost                      | Total infrastructure, API, library, and hosting cost shall be \$0 using open-source and free-tier services.                                                                                      | Review              |
| NFR-007 | Availability              | Public dashboard shall be accessible over HTTPS at `https://betacap.yudaworks.com` (Streamlit Community Cloud + Cloudflare custom domain/redirect).                                              | Inspection          |
| NFR-008 | Usability / Accessibility | Key charts and badges shall pair color with text labels, equations, or markers so information is not conveyed by color alone.                                                                    | Inspection          |

## 3.3. Technical / System Requirements

| ID      | Requirement    | Specification                                                                                                          |
| ------- | -------------- | ---------------------------------------------------------------------------------------------------------------------- |
| SYS-001 | Python Runtime | `requires-python = ">=3.12"` (local dev: Python 3.14; cloud runtime aligned with Streamlit Community Cloud support).   |
| SYS-002 | Package Layout | `src/` layout managed exclusively with `uv` (`pyproject.toml` + `uv.lock`); importable package `beta_capm_regression`. |
| SYS-003 | Local Hardware | Windows PC — 8th Gen Intel Core i7-8750H (12 CPUs, ~2.20 GHz), 24 GB RAM, NVIDIA GeForce GTX 1050 (4 GB VRAM).         |

## 3.4. Interface Requirements

- **User Interface:** Streamlit web application with sidebar controls, KPI cards, multi-ticker summary table, tabbed main views (Overview / Rolling Beta / SML / Residual Diagnostics), and expandable educational sections.
- **Software / Library API:** Pure Python functions accepting `pandas.DataFrame`/`Series` and typed scalars, returning structured `pandas` objects or dataclasses.
- **External API:** `yfinance` historical market data endpoints (read-only, no API key).

## 3.5. Data Requirements

- **Inputs:** Tickers (`list[str]`, 1–10 items), benchmark ticker (`str`, default `"^GSPC"`), Start/End Date (`datetime.date`), frequency (`"D" | "W" | "M"`), price basis (`"Adj Close" | "Close"`), missing-data policy (`"drop" | "ffill"`), return type (`"simple" | "log"`), optional manual annualized $R_f$ (`float`), rolling window (`int >= 5`).
- **Standardized Returns Contract:** `pandas.DataFrame` with sorted `DatetimeIndex` named `Date` and one numeric column per ticker symbol.
- **Validation:** Reject empty/invalid ticker lists, `< 1` or `> 10` tickers, `start_date >= end_date`, invalid enum values, rolling windows smaller than minimum or exceeding sample length, and zero-variance benchmark return series.

---

# 4. Proposed Solution & Design

## 4.1. Solution Overview

A five-module architecture strictly separates market data ingestion & alignment (`data.py`), pure OLS CAPM analytics (`capm.py`), Plotly visualization builders (`charts.py`), educational prose (`explanations.py`), and Streamlit UI orchestration (`app.py`).

## 4.2. System Architecture

```mermaid
flowchart LR
    U["User / Browser"] --> UI["app.py (Streamlit UI)"]
    UI --> CACHE["Streamlit Cache (ttl=3600s)"]
    CACHE --> DATA["data.py (yfinance, Alignment, Returns, Rf)"]
    DATA --> YF[("yfinance API")]
    DATA --> CAPM["capm.py (statsmodels OLS, Rolling Beta, SML, Diagnostics)"]
    CAPM --> CHARTS["charts.py (Plotly Figures)"]
    EXP["explanations.py (In-App Education & Badges)"] --> UI
    CHARTS --> UI
    CAPM --> UI
```

## 4.3. Component Breakdown

| Component                                  | Description                    | Responsibility                                                                                                                                                                     |
| ------------------------------------------ | ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/beta_capm_regression/data.py`         | Data loader & returns contract | Fetch tickers, $R_m$, and `^IRX` via `yfinance`; normalize `MultiIndex` columns; resample D/W/M; align dates (`drop`/`ffill`); compute `simple`/`log` returns; de-annualize $R_f$. |
| `src/beta_capm_regression/capm.py`         | OLS & CAPM calculation engine  | Excess returns, `statsmodels.api.OLS` summary dataclass, 95% CIs, significance flags, risk-profile labels, rolling $\beta$, SML coordinates, residuals & Jarque-Bera test.         |
| `src/beta_capm_regression/charts.py`       | Plotly figure builders         | Interactive scatter (+ OLS line & 95% CI band), rolling $\beta$ chart, SML chart, residuals vs. fitted, residual histogram.                                                        |
| `src/beta_capm_regression/explanations.py` | Educational copy module        | Tooltips, plain-English interpretation templates, significance badges, cross-market $R_f$ warning, log-return caveat, formula reference.                                           |
| `src/beta_capm_regression/app.py`          | Streamlit UI layer             | Sidebar controls, `@st.cache_data(ttl=3600)` wrappers, KPI row, tabs, comparison table, graceful error/warning banners.                                                            |

## 4.4. Workflow / Operational Flow

1. User enters 1–10 stock tickers, benchmark $R_m$, date range, frequency, price basis, return type, alignment policy, and $R_f$ mode (auto `^IRX` or manual annualized %).
2. `app.py` validates inputs and calls cached `data.py` loaders to retrieve/align prices and `^IRX` (falling back cleanly to manual `0.0%` + warning if `^IRX` fails).
3. `data.py` returns aligned equity/benchmark returns and period-matched $R_f$ series.
4. `capm.py` runs OLS regressions for each ticker, computes rolling $\beta$, SML points, and residual diagnostics.
5. `charts.py` builds Plotly figures; `explanations.py` supplies plain-English interpretations and warnings.
6. `app.py` renders KPI cards, comparison table, charts, diagnostics tab, and educational expanders.

## 4.5. Design Decisions

| ID     | Decision                                                                                                | Rationale                                                                                                                                                     | Alternatives Considered                                             |
| ------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| DD-001 | Use time-varying `^IRX` series with compound de-annualization $(1 + y/100)^{1/N} - 1$ + manual override | Reflects changing rate regimes accurately and preserves exact compounding consistency; override handles non-US benchmarks and fetch failures. (See ADR-0001.) | Static latest-yield snapshot; linear $y/N$; fixed `0%`.             |
| DD-002 | Use `statsmodels.api.OLS` (and `jarque_bera`)                                                           | Industry-standard, battle-tested OLS engine providing exact SE, t-stat, p-value, 95% CI, $R^2$, Adj $R^2$, and diagnostics out of the box. (See ADR-0001.)    | Manual NumPy/Pandas closed-form formulas; `scipy.stats.linregress`. |
| DD-003 | Deploy on Streamlit Community Cloud + Cloudflare (`betacap.yudaworks.com`)                              | Persistent Python runtime fits 1–2 day timeline with zero CORS/Wasm friction. (See ADR-0001.)                                                                 | `stlite` (Pyodide) on Cloudflare Pages.                             |
| DD-004 | Use `uv` (`requires-python = ">=3.12"`), `ruff`, `pyright`, mandatory `pre-commit`                      | Reproducible lockfile, fast checks, and cloud wheel compatibility matching author's previous project standard.                                                | Plain `venv` + unpinned `requirements.txt`.                         |
| DD-005 | Keep residual diagnostics in a separate tab + isolate copy in `explanations.py`                         | Preserves statistical rigor for hiring managers without overwhelming beginners on the main view.                                                              | Placing all diagnostic plots stacked on one long page.              |

---

# 5. Technology Stack & Resources

## 5.1. Software & Development Tools

| Technology / Tool                 | Version                | Purpose                                                           |
| --------------------------------- | ---------------------- | ----------------------------------------------------------------- |
| Python                            | `>=3.12` (local: 3.14) | Core language                                                     |
| `uv`                              | Latest compatible      | Environment, dependency, and lockfile management                  |
| `pandas` / `numpy`                | Latest compatible      | Time-series alignment, resampling, returns, vectorized math       |
| `statsmodels`                     | Latest compatible      | OLS regression, CIs, p-values, residuals, Jarque-Bera test        |
| `plotly`                          | Latest compatible      | Interactive scatter, rolling $\beta$, SML, and diagnostic charts  |
| `streamlit`                       | Latest compatible      | Interactive web dashboard UI                                      |
| `yfinance`                        | Latest compatible      | Historical stock, benchmark, and `^IRX` data retrieval            |
| `pytest` / `pytest-cov`           | Latest compatible      | Unit testing and coverage reporting                               |
| `ruff` / `pyright` / `pre-commit` | Latest compatible      | Linting, formatting, static type checking, mandatory commit hooks |

## 5.2. Hardware / Physical Components

N/A (software-only project; developed on Windows PC — 8th Gen Intel Core i7-8750H, 24 GB RAM, NVIDIA GeForce GTX 1050 4 GB VRAM).

## 5.3. Datasets / External Resources

| Resource                  | Source                       | Purpose                                                | License / Access                |
| ------------------------- | ---------------------------- | ------------------------------------------------------ | ------------------------------- |
| Equity & Benchmark Prices | Yahoo Finance via `yfinance` | Stock and benchmark index price series (`^GSPC`, etc.) | Free public access (no API key) |
| Risk-Free Rate Proxy      | Yahoo Finance (`^IRX`)       | 13-week US Treasury Bill annualized yield              | Free public access (no API key) |

## 5.4. Development Environment

Windows PC, VS Code, Antigravity, `uv`, Git/GitHub (`https://github.com/agrahub/beta-capm-regression`), Cloudflare (`betacap.yudaworks.com`).

---

# 6. Implementation Plan

## 6.1. Development Methodology

Iterative, test-first development targeting a 1–2 day turnaround: repo scaffolding → core data & OLS engine → unit tests → educational copy & Plotly charts → Streamlit UI → verification & deployment.

## 6.2. Development Phases

| Phase              | Description                                                       | Deliverable                             | Status      |
| ------------------ | ----------------------------------------------------------------- | --------------------------------------- | ----------- |
| 1. Planning        | Brief analysis, discovery interview, Phase 3 approval             | Approved Project Definition Summary     | Completed   |
| 2. Documentation   | Generate PSD, PCS, README, AGENTS.md, ADR-0001                    | Initial project doc suite               | In Progress |
| 3. Repository Init | Scaffold `src/` layout, `uv`, `ruff`, `pyright`, `pre-commit`     | Ready-to-code repo skeleton             | Not Started |
| 4. Core Engine     | Implement `data.py` and `capm.py`                                 | Decoupled tested data & OLS library     | Not Started |
| 5. UI & Education  | Implement `explanations.py`, `charts.py`, `app.py`                | Working interactive Streamlit dashboard | Not Started |
| 6. Testing & Docs  | `>85%` `pytest` coverage, `ruff`/`pyright`, `docs/methodology.md` | Verified codebase & methodology guide   | Not Started |
| 7. Deployment      | Deploy to Streamlit Community Cloud + `betacap.yudaworks.com`     | Live HTTPS URL + updated README         | Not Started |

## 6.3. Implementation Details

Core mathematical definitions (expanded in `docs/methodology.md` during implementation):

- **Simple return:** $r_t = \frac{P_t}{P_{t-1}} - 1$
- **Log return:** $r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$
- **Compound $R_f$ de-annualization:** $r_{f,t} = \left(1 + \frac{y_t}{100}\right)^{1/N} - 1$, with $N \in \{252, 52, 12\}$
- **CAPM Excess-Return OLS:** $R_{i,t} - R_{f,t} = \alpha + \beta (R_{m,t} - R_{f,t}) + \varepsilon_t$
- **Annualized Alpha:** $(1 + \alpha_{\text{period}})^N - 1$ (for simple returns) or $\alpha_{\text{period}} \cdot N$ (for log returns)
- **Annualized Residual Volatility:** $\sigma_{\varepsilon,\text{period}} \cdot \sqrt{N}$
- **SML Theoretical Line:** $E(R_i) = \bar{R}_{f,\text{ann}} + \beta_i (\bar{R}_{m,\text{ann}} - \bar{R}_{f,\text{ann}})$

## 6.4. Project Structure

```text
beta-capm-regression/
├── src/
│   └── beta_capm_regression/
│       ├── __init__.py
│       ├── data.py
│       ├── capm.py
│       ├── charts.py
│       ├── explanations.py
│       └── app.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   └── test_capm.py
├── docs/
│   ├── PROJECT_SPECIFICATION.md
│   ├── PROJECT_CODING_STANDARDS.md
│   ├── methodology.md          # Planned during implementation
│   └── adr/
│       └── 0001-rf-methodology-and-ols-backend.md
├── AGENTS.md
├── SOFTWARE_DEVELOPMENT_GUIDELINES.md
├── README.md
├── LICENSE
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── .gitignore
```

---

# 7. Verification & Validation

## 7.1. Verification Strategy

Deterministic `pytest` unit tests using synthetic DataFrames and mocked `yfinance` calls (zero live network requests), static checks (`ruff`, `pyright`) via mandatory `pre-commit`, and manual end-to-end inspection of the live Streamlit dashboard.

## 7.2. Test Plan

| Test ID | Requirement ID          | Test Description                                                                                                        | Expected Result                                                                                 | Status  |
| ------- | ----------------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------- |
| TST-001 | FR-001, FR-014          | Mock `yfinance` for 1–10 valid, invalid, empty, and `>10` ticker inputs                                                 | Normalized prices returned; invalid/out-of-bounds raises clear `ValueError`                     | Pending |
| TST-002 | FR-002, FR-003, NFR-002 | Convert `^IRX` yield (in %) to D/W/M period rates; test bond-holiday ffill, manual override, and fetch failure fallback | Matches $(1+y/100)^{1/N}-1$ within `1e-9`; override supersedes; failure yields fallback warning | Pending |
| TST-003 | FR-005, FR-006          | Test `Adj Close`/`Close`, D/W/M resampling, `drop`/`ffill` alignment, and `simple`/`log` returns                        | Standardized `(Date, ticker)` DataFrame matching reference within `1e-9`                        | Pending |
| TST-004 | FR-007, NFR-002         | Run CAPM OLS on synthetic series with known true $\alpha, \beta, \sigma_\varepsilon$                                    | Estimates, SE, t-stat, p-value, CI, $R^2$, Adj $R^2$ match reference within `1e-9`              | Pending |
| TST-005 | FR-008                  | Classify betas around boundaries (`0.79`, `0.80`, `1.20`, `1.21`)                                                       | Exact labels: Defensive / Market-Like / Aggressive                                              | Pending |
| TST-006 | FR-009, FR-014          | Rolling $\beta$ calculation across valid windows and insufficient-length series                                         | Matches exact windowed OLS slopes within `1e-9`; handles short series gracefully                | Pending |
| TST-007 | FR-010, FR-011          | SML theoretical line coordinates and residual Jarque-Bera statistics                                                    | Matches reference formulas and `statsmodels.jarque_bera` within `1e-9`                          | Pending |
| TST-008 | NFR-003                 | Run `uv run pytest --cov=beta_capm_regression`                                                                          | Line coverage `>85%` on calculation modules                                                     | Pending |
| TST-009 | NFR-001                 | Inspect imports in `data.py`, `capm.py`, `explanations.py`                                                              | Zero `streamlit` or `plotly` imports                                                            | Pending |

## 7.3. Validation Criteria

All OLS math matches independent reference calculations, `https://betacap.yudaworks.com` loads cleanly with default tickers and `^GSPC` / `^IRX`, and both audiences (recruiters and beginners) can read outputs unambiguously.

## 7.4. Performance Evaluation

- Unit tests execute in seconds locally with zero network calls.
- Interactive parameter changes recompute smoothly from cached price series (`ttl=3600`).

## 7.5. Requirements Traceability

| Requirement ID         | Design / Component     | Implementation Reference                 | Test ID    |
| ---------------------- | ---------------------- | ---------------------------------------- | ---------- |
| FR-001, FR-014         | Data Loader            | `data.py`                                | TST-001    |
| FR-002, FR-003         | Risk-Free Rate Handler | `data.py`                                | TST-002    |
| FR-005, FR-006         | Alignment & Returns    | `data.py`                                | TST-003    |
| FR-007                 | OLS Engine             | `capm.py`                                | TST-004    |
| FR-008                 | Risk Classifier        | `capm.py`                                | TST-005    |
| FR-009                 | Rolling Beta           | `capm.py`                                | TST-006    |
| FR-010, FR-011         | SML & Diagnostics      | `capm.py`                                | TST-007    |
| FR-004, FR-012, FR-013 | Charts, Education & UI | `charts.py`, `explanations.py`, `app.py` | Inspection |
| NFR-001                | Layer Isolation        | `data.py`, `capm.py`, `explanations.py`  | TST-009    |
| NFR-003                | Test Coverage          | `tests/`                                 | TST-008    |

---

# 8. Risks, Assumptions & Constraints

## 8.1. Assumptions

- `yfinance` remains publicly accessible without API keys and continues reporting `^IRX` in annualized percentage points.
- Streamlit Community Cloud supports `pyproject.toml` (or exported `requirements.txt`) with Python `>=3.12` and installs `statsmodels` cleanly.
- Cloudflare custom domain/redirect routes `betacap.yudaworks.com` cleanly to the deployed app.

## 8.2. Constraints

- Strictly \$0 budget (free and open-source stack only).
- 1–2 day target turnaround.
- Individual developer (Agra Yuda).

## 8.3. Dependencies

- Python packages listed in Section 5.1.
- Yahoo Finance availability via `yfinance`.
- GitHub, Streamlit Community Cloud, and Cloudflare accounts.

## 8.4. Risk Assessment

| ID      | Risk                                                              | Probability | Impact | Mitigation Strategy                                                                                                                             |
| ------- | ----------------------------------------------------------------- | ----------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| RSK-001 | `yfinance` rate limits or `MultiIndex` schema shifts              | Medium      | Medium | Cache with `ttl=3600`, normalize columns in `data.py`, mock in tests.                                                                           |
| RSK-002 | `^IRX` missing dates / fetch failures / non-US benchmark mismatch | Medium      | Medium | Forward-fill bond holidays, fallback to manual `0.0%` + warning banner, show cross-market warning when $R_m \neq \text{\textasciicircum GSPC}$. |
| RSK-003 | Python 3.14 cloud wheel mismatch for `statsmodels`                | Low–Medium  | Medium | Set `requires-python = ">=3.12"` and verify cloud deployment early.                                                                             |
| RSK-004 | Beginners misinterpreting insignificant $\alpha$ or low $R^2$     | Medium      | Medium | Display 5% significance badges, CIs, and plain-English callouts via `explanations.py`.                                                          |
| RSK-005 | Scope creep exceeding 1–2 day timeline                            | Medium      | Medium | Keep multi-factor models, robust SE, adjusted betas, and exports strictly in v2.                                                                |

---

# 9. Results & Evaluation

_To be completed after implementation, testing, and deployment._

---

# 10. Limitations & Future Improvements

## 10.1. Current Limitations

- Depends on Yahoo Finance data availability and historical accuracy via `yfinance`.
- `^IRX` is a US Treasury yield; non-US benchmarks require manually overriding $R_f$ for economic consistency.
- Standard OLS assumes homoskedastic, independent residuals; financial returns frequently exhibit volatility clustering and fat tails.
- Daily regressions comparing non-US equities against `^GSPC` may underestimate $\beta$ due to non-overlapping trading hours (weekly/monthly resampling mitigates this).

## 10.2. Future Improvements (v2 Backlog)

- Integration into an aggregate quant/portfolio dashboard alongside _Returns Volatility Dashboard_ (`volda.yudaworks.com`) and _Correlation Heatmap_ (`corrheat.yudaworks.com`).
- Upside vs. Downside Beta (bull/bear market regime splits).
- Blume-adjusted Beta and Vasicek shrinkage Beta.
- Robust standard errors (HC3 / Newey-West HAC).
- Exportable regression tables (CSV) and chart snapshots.

## 10.3. Potential Extensions

- Fama-French 3-factor / Carhart 4-factor regressions for multi-factor attribution.

---

# 11. References & Supporting Materials

## 11.1. References

1. ISO/IEC/IEEE 29148:2018 — Systems and software engineering — Life cycle processes — Requirements engineering.
2. Sharpe, W. F. (1964). _Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk._ Journal of Finance.
3. `statsmodels` OLS documentation — https://www.statsmodels.org/stable/regression.html
4. `yfinance` documentation — https://ranaroussi.github.io/yfinance/

## 11.2. Supporting Documents

- `docs/PROJECT_CODING_STANDARDS.md`
- `docs/adr/0001-rf-methodology-and-ols-backend.md`
- `SOFTWARE_DEVELOPMENT_GUIDELINES.md`
- `AGENTS.md`
- `README.md`

## 11.3. Glossary & Abbreviations

| Term                      | Definition                                                                                      |
| ------------------------- | ----------------------------------------------------------------------------------------------- |
| Beta ($\beta$)            | Slope of excess-return OLS regression; measures asset sensitivity to market excess returns.     |
| Jensen's Alpha ($\alpha$) | Intercept of excess-return OLS regression; excess return beyond CAPM prediction.                |
| $R^2$                     | Coefficient of determination; fraction of asset excess-return variance explained by the market. |
| SML                       | Security Market Line: $E(R_i) = R_f + \beta_i (E(R_m) - R_f)$.                                  |
| `^IRX`                    | Yahoo Finance ticker for the 13-week US Treasury Bill annualized yield.                         |
| Jarque-Bera               | Goodness-of-fit test assessing whether regression residuals follow a normal distribution.       |

---

# 12. Document Revision History

| Version | Date       | Author    | Description of Changes                                                    |
| ------- | ---------- | --------- | ------------------------------------------------------------------------- |
| 1.0.0   | 2026-12-27 | Agra Yuda | Initial draft generated from approved Phase 3 Project Definition Summary. |

---

**END OF DOCUMENT**
