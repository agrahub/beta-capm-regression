# Beta & CAPM Regression

> A modular, tested Python library and interactive Streamlit + Plotly web dashboard for running OLS CAPM regressions on stock excess returns—combining statistical rigor for hiring managers with plain-English explanations for beginners.

---

## Table of Contents

- [Overview](#1-overview)
- [Features](#2-features)
- [Demo / Screenshots](#3-demo--screenshots)
- [Architecture & Methodology](#4-architecture--methodology)
- [Technology Stack](#5-technology-stack)
- [Prerequisites](#6-prerequisites)
- [Installation](#7-installation)
- [Usage](#8-usage)
- [Configuration](#9-configuration)
- [Project Structure](#10-project-structure)
- [Documentation](#11-documentation)
- [Testing & Validation](#12-testing--validation)
- [Deployment](#13-deployment)
- [Limitations](#14-limitations)
- [Roadmap](#15-roadmap)
- [Contributing](#16-contributing)
- [License](#17-license)
- [Contact](#18-contact)

---

# 1. Overview

## 1.1. Introduction

Beta & CAPM Regression retrieves historical stock prices, a configurable market benchmark ($R_m$, default `^GSPC`), and a time-varying risk-free rate proxy ($R_f$, auto-fetched `^IRX` via `yfinance` with manual annualized override). It aligns excess returns into a standardized `(Date index, ticker columns)` matrix and runs `statsmodels` OLS regressions strictly decoupled from the Streamlit UI.

## 1.2. Motivation

Built as the third standalone quantitative finance portfolio project (following _Returns Volatility Dashboard_ at `volda.yudaworks.com` and _Correlation Heatmap_ at `corrheat.yudaworks.com`) to understand CAPM regression mechanics independently before potentially combining components into an aggregate portfolio/risk dashboard.

## 1.3. Objectives

- Expose every regression assumption transparently (benchmark, $R_f$ source/override, date range, frequency, price basis, return type, missing-data policy).
- Pair rigorous OLS outputs (95% CI, t-stat, p-value, residual diagnostics, Jarque-Bera test) with plain-English explanations in `explanations.py`.
- Maintain `>85%` `pytest` coverage on calculation modules with zero live network calls in unit tests.

## 1.4. Intended Audience

Technical recruiters, hiring managers, quantitative finance beginners, finance students, and retail investors exploring systematic risk and risk-adjusted return.

---

# 2. Features

- **Excess-Return Scatter Plot:** Interactive Plotly scatter with fitted OLS line, 95% confidence band, equation annotation, and rich hover tooltips.
- **KPI Summary & Multi-Ticker Table:** $\beta$ (with 95% CI and _Defensive / Market-Like / Aggressive_ label), period & annualized Jensen's $\alpha$, $R^2$ / Adj $R^2$, SE, t-stat, p-value, 5% significance flag, residual volatility ($\sigma_\varepsilon$), and CAPM-implied expected return.
- **Rolling Beta Over Time:** Interactive line chart with adjustable window, $\beta = 1.0$ reference line, and optional full-sample $\beta$ baseline.
- **Security Market Line (SML):** Visualizes realized annualized total return vs. estimated $\beta$ against theoretical CAPM expectations.
- **Residual Diagnostics Tab:** Residuals vs. fitted values, residual histogram, and Jarque-Bera normality cue.
- **Auto-Fetched & Customizable $R_f$:** Time-varying `^IRX` with compound de-annualization, manual annualized % override, failure fallback, and cross-market mismatch warning.
- **In-App Educational Explanations:** Contextual tooltips, plain-English callouts, and an expandable math reference.

---

# 3. Demo / Screenshots

- **Live Demo:** [https://betacap.yudaworks.com](https://betacap.yudaworks.com)
- **Screenshots:** _[Placeholder — add dashboard screenshots after implementation]_

---

# 4. Architecture & Methodology

The repository separates pure data loading (`data.py`), OLS CAPM math (`capm.py`), and educational copy (`explanations.py`) from Plotly chart builders (`charts.py`) and the Streamlit UI (`app.py`).

```mermaid
flowchart LR
    U["User / Browser"] --> UI["app.py (Streamlit UI)"]
    UI --> DATA["data.py (yfinance, Returns & Rf)"]
    DATA --> CAPM["capm.py (statsmodels OLS, Rolling Beta, SML)"]
    CAPM --> CHARTS["charts.py (Plotly Figures)"]
    EXP["explanations.py (In-App Education)"] --> UI
    CHARTS --> UI
```

Detailed mathematical formulas and assumptions will be documented in `docs/methodology.md` during implementation.

---

# 5. Technology Stack

| Technology / Tool                 | Version                | Purpose                                               |
| --------------------------------- | ---------------------- | ----------------------------------------------------- |
| Python                            | `>=3.12` (local: 3.14) | Core language                                         |
| `uv`                              | Latest compatible      | Environment and lockfile management                   |
| `pandas` / `numpy`                | Latest compatible      | Time-series alignment, returns, numerical computation |
| `statsmodels`                     | Latest compatible      | OLS regression, CIs, p-values, Jarque-Bera test       |
| `yfinance`                        | Latest compatible      | Historical stock, benchmark, and `^IRX` retrieval     |
| `plotly`                          | Latest compatible      | Interactive visualizations                            |
| `streamlit`                       | Latest compatible      | Web dashboard UI                                      |
| `pytest` / `pytest-cov`           | Latest compatible      | Automated testing and coverage                        |
| `ruff` / `pyright` / `pre-commit` | Latest compatible      | Linting, formatting, type checking, commit hooks      |

---

# 6. Prerequisites

- `uv`
- Python `>=3.12`
- Git
- Internet access (for live `yfinance` market data fetching)

---

# 7. Installation

```bash
git clone https://github.com/agrahub/beta-capm-regression.git
cd beta-capm-regression
uv sync
uv run pre-commit install  # mandatory: runs ruff + pyright checks on git commit
```

_(Note: `pyproject.toml`, `uv.lock`, and package files will be created during repository initialization.)_

---

# 8. Usage

```bash
# [Placeholder — confirm exact entry command after repository initialization]
uv run streamlit run src/beta_capm_regression/app.py
```

---

# 9. Configuration

| Parameter              | Description                                           | Default Value                        |
| ---------------------- | ----------------------------------------------------- | ------------------------------------ |
| Tickers                | Stocks to analyze (1–10 tickers)                      | `AAPL`, `MSFT`, `NVDA`, `JPM`, `XOM` |
| Benchmark ($R_m$)      | Market index or ETF ticker                            | `^GSPC` (S&P 500)                    |
| Risk-Free Rate ($R_f$) | Auto-fetched `^IRX` or manual annualized %            | Auto (`^IRX`, override available)    |
| Date Range             | Start and End Date                                    | 3 years ending today                 |
| Frequency              | Resampling frequency (`Daily` / `Weekly` / `Monthly`) | `Daily`                              |
| Price Basis            | `Adj Close` or raw `Close`                            | `Adj Close`                          |
| Return Type            | `Simple` or `Log`                                     | `Simple`                             |
| Missing Data           | Alignment policy (`drop` / `ffill`)                   | `drop`                               |
| Rolling Window         | Observations per rolling $\beta$ window               | `126` (D) / `26` (W) / `12` (M)      |
| Cache TTL              | Streamlit `yfinance` cache lifetime                   | `3600` seconds (1 hour)              |

---

# 10. Project Structure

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
├── uv.lock
└── pyproject.toml
```

---

# 11. Documentation

| Document                                                                                              | Description                                                         |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| [AI Agent Instructions](AGENTS.md)                                                                    | Instructions and workflows for AI coding agents.                    |
| [Software Development Guidelines](https://www.google.com/search?q=SOFTWARE_DEVELOPMENT_GUIDELINES.md) | General software engineering principles and practices.              |
| [Project Specification](https://www.google.com/search?q=docs%2FPROJECT_SPECIFICATION.md)              | Project requirements, scope, architecture, and implementation plan. |
| [Project Coding Standards](https://www.google.com/search?q=docs%2FPROJECT_CODING_STANDARDS.md)        | Project-specific coding conventions and implementation standards.   |
| [Architecture Decision Records](https://www.google.com/search?q=docs%2Fadr%2F)                        | Records of significant architectural and technical decisions.       |

---

# 12. Testing & Validation

```bash
uv run pytest --cov=beta_capm_regression --cov-report=term-missing
uv run ruff check .
uv run pyright
```

Target: `>85%` coverage on `src/beta_capm_regression/` calculation modules with zero live network calls in unit tests.

---

# 13. Deployment

Target platform: **Streamlit Community Cloud** connected to this GitHub repository, routed through **Cloudflare** custom domain / single redirect at `https://betacap.yudaworks.com`. Final deployment steps will be updated once live.

---

# 14. Limitations

- Not investment advice; strictly educational and analytical.
- Depends on Yahoo Finance data availability via `yfinance`.
- Auto-fetched `^IRX` is a US Treasury yield; use the manual $R_f$ override when analyzing non-US benchmarks (e.g., `^JKSE`).
- Standard OLS assumes homoskedastic, independent residuals; daily regressions across time zones may understate $\beta$.

---

# 15. Roadmap

- [ ] v1: Core library, `explanations.py`, `pytest` suite (`>85%` coverage), Streamlit + Plotly dashboard, public deployment at `betacap.yudaworks.com`.
- [ ] v2: Upside/Downside Beta, Blume/Vasicek adjusted Beta, robust SE (HC3 / Newey-West), CSV/chart export, integration into an aggregate quant dashboard.

---

# 16. Contributing

1. Fork the repository.
2. Create a new branch for your changes.
3. Implement changes following `docs/PROJECT_CODING_STANDARDS.md`.
4. Ensure `uv run pre-commit run --all-files` and `uv run pytest` pass.
5. Submit a pull request.

---

# 17. License

This project is distributed under the [MIT](https://www.google.com/search?q=LICENSE) License.

---

# 18. Contact

**Author:** Agra Yuda

- GitHub: https://github.com/agrahub
- Email: hub.agrayuda@gmail.com
- Live App: https://betacap.yudaworks.com
