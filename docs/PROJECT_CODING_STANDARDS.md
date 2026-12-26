# PROJECT CODING STANDARDS

## 1. Document Control

| Field            | Description              |
| ---------------- | ------------------------ |
| Document Name    | Project Coding Standards |
| Project Name     | Beta & CAPM Regression   |
| Document Version | 1.0.0                    |
| Status           | Completed                |
| Last Updated     | 2026-12-27               |
| Maintained By    | Agra Yuda                |

## 2. Purpose and Scope

### 2.1 Purpose

This document defines Python, framework, formatting, dependency, and testing conventions specific to `beta-capm-regression` to maintain consistency, readability, and maintainability.

### 2.2 Applicability

Applies to all source code in `src/beta_capm_regression/`, automated tests in `tests/`, and project configuration files.

### 2.3 Relationship with Other Documents

| Document                             | Responsibility                                  |
| ------------------------------------ | ----------------------------------------------- |
| `AGENTS.md`                          | Instructions and workflow for AI coding agents. |
| `SOFTWARE_DEVELOPMENT_GUIDELINES.md` | General software engineering principles.        |
| `docs/PROJECT_SPECIFICATION.md`      | Project requirements and specifications.        |
| `README.md`                          | Project overview, setup, and usage.             |
| `docs/adr/`                          | Architectural and technical decision records.   |

## 3. General Coding Conventions

### 3.1 Naming Conventions

| Element         | Convention         | Example                |
| --------------- | ------------------ | ---------------------- |
| Variables       | `snake_case`       | `rolling_window`       |
| Constants       | `UPPER_SNAKE_CASE` | `DEFAULT_BENCHMARK`    |
| Functions       | `snake_case`       | `run_capm_regression`  |
| Classes         | `PascalCase`       | `CAPMResult`           |
| Modules / Files | `snake_case.py`    | `capm.py`              |
| Packages        | `snake_case`       | `beta_capm_regression` |

### 3.2 Formatting and Style

Formatting and import sorting are enforced by **`ruff`** configured in `pyproject.toml`:

- Indentation: 4 spaces (PEP 8).
- Maximum line length: 88 characters (Ruff default).
- Quote style: Double quotes (`"`).
- Import organization: Standard library, third-party, local package (`ruff` rule set `I`).

### 3.3 Comments and Documentation

- Document public functions in `data.py`, `capm.py`, and `charts.py` using Google- or NumPy-style docstrings (parameters, return types, exceptions, and units).
- Explain non-obvious quantitative guards (e.g., dividing `^IRX` by `100` prior to de-annualizing, distinguishing simple vs. log alpha annualization).
- Keep user-facing educational explanations inside `explanations.py` rather than embedding long prose strings in `app.py`.
- Avoid redundant comments that merely restate obvious code.

## 4. Language-Specific Standards

### 4.1 Python

**Version and Compatibility**

- Required language version: `>=3.12` (local dev: Python 3.14).

**Coding Conventions**

- Use explicit type annotations on all public function signatures (`from __future__ import annotations` where helpful).
- Use `dataclasses.dataclass(frozen=True)` for structured regression result records (e.g., `CAPMResult`).
- Prefer vectorized `pandas` / `numpy` operations over explicit Python loops where practical.
- Raise explicit exceptions (`ValueError`, `RuntimeError`) with actionable messages rather than returning silent `None` on invalid inputs.
- Use `Literal` types for constrained parameters (`"simple" | "log"`, `"drop" | "ffill"`, `"D" | "W" | "M"`, `"Adj Close" | "Close"`).

**Code Quality Tools**

- Linter & Formatter: `ruff check` and `ruff format` (configured in `pyproject.toml`).
- Type Checker: `pyright` (run via `uv run pyright`).
- Pre-commit Hooks: **Mandatory** `pre-commit` configured in `.pre-commit-config.yaml` running `ruff-check`, `ruff-format`, and `pyright` before commits (install with `uv run pre-commit install`).

## 5. Framework and Library Conventions

### 5.1 `pandas` & `numpy`

- Never mutate caller `DataFrame` / `Series` inputs in place; return new objects.
- Maintain the standardized returns-table shape: sorted `DatetimeIndex` named `Date`, one numeric column per ticker symbol.
- Explicitly document units (period decimal return vs. annualized % yield) in parameter names and docstrings.

### 5.2 `statsmodels`

- Isolate OLS regression calls and diagnostic tests (`sm.OLS`, `sm.add_constant`, `jarque_bera`) strictly inside `capm.py`.
- Explicitly align `y` and `X` indices and validate non-zero variance in market excess returns before fitting `sm.OLS`.
- Always specify `has_constant="add"` or call `sm.add_constant(x, prepend=True)` consistently and read parameter names explicitly rather than assuming fragile positional indices.

### 5.3 `yfinance`

- Isolate all `yfinance` API calls strictly inside `data.py`; never import `yfinance` in `capm.py`, `charts.py`, or `explanations.py`.
- Normalize both single-ticker and multi-ticker `MultiIndex` column layouts returned by `yfinance`.
- Treat `^IRX` values explicitly as annualized percentage points (divide by `100.0` before compound de-annualization).

### 5.4 `streamlit` & `plotly`

- Keep `streamlit` code strictly inside `app.py`.
- Wrap `yfinance` fetches with `@st.cache_data(ttl=3600)`.
- Build Plotly `go.Figure` objects inside `charts.py` and pass them to `st.plotly_chart(...)` in `app.py`.
- Pair colors with explicit labels, markers, hover text, or badges (e.g., _Defensive / Market-Like / Aggressive_, _Significant / Not Significant at 5%_) so charts never rely on color alone.

## 6. Code Organization and Dependency Conventions

### 6.1 Module and Component Conventions

- `data.py`, `capm.py`, and `explanations.py` MUST NOT import `streamlit` or `plotly`.
- Keep each module focused on one layer:
  - `data.py` — data loading, cleaning, alignment, returns calculation, $R_f$ fetching & de-annualization.
  - `capm.py` — excess returns, OLS regression, risk classification, rolling $\beta$, SML, residual diagnostics.
  - `charts.py` — Plotly figures.
  - `explanations.py` — concise in-app educational text, warnings, badges, and tooltip constants.
  - `app.py` — Streamlit UI wiring and caching.

### 6.2 Dependency Conventions

- Manage dependencies exclusively with `uv` and commit `uv.lock` for reproducibility.
- Declare runtime and dev dependencies in `pyproject.toml`. (Export `requirements.txt` only if required by Streamlit Community Cloud.)
- Do not introduce direct dependencies already satisfied by `statsmodels` (e.g., do not add standalone `scipy` unless directly imported).

## 7. Error Handling and Logging Conventions

- Validate inputs at module boundaries: ticker count (`1 <= len <= 10`), date range (`start < end`), valid enum values, non-zero benchmark variance, rolling window bounds.
- Surface user-facing errors and fallback warnings cleanly in Streamlit via `st.error()` / `st.warning()` / `st.info()` instead of raw tracebacks.
- Do not silently suppress exceptions.

## 8. Testing Code Conventions

### 8.1 Test Organization

- Test directory: `tests/` mirroring `src/beta_capm_regression/` (`test_data.py`, `test_capm.py`).
- Test functions named `test_<unit>_<scenario>_<expected>()`.
- Shared synthetic DataFrames and mocked `yfinance` responses placed in `tests/conftest.py`.

### 8.2 Test Implementation

- Unit tests MUST be deterministic and MUST NOT make live network calls to `yfinance`.
- Verify numerical results using `pytest.approx` or `np.testing.assert_allclose` with tolerance `1e-9`.
- Run coverage via `uv run pytest --cov=beta_capm_regression --cov-report=term-missing`.

## 9. Project-Specific Implementation Restrictions

- Do not hardcode ticker symbols, benchmark tickers, or rolling defaults inside `capm.py`; pass them as parameters with documented defaults.
- Do not mix UI widgets or Streamlit caching decorators into `data.py` or `capm.py`.
- Do not use raw `pip` or `venv` commands; use `uv` exclusively.
- Do not bypass `ruff`, `pyright`, or `pre-commit` checks without documented justification.

## 10. Exceptions and Deviations

Deviations require clear justification. Significant architectural or technical deviations should be recorded as an ADR in `docs/adr/`.

## 11. References and Supporting Materials

| Reference                   | Description                                                           |
| --------------------------- | --------------------------------------------------------------------- |
| PEP 8                       | Python style guide.                                                   |
| Ruff Documentation          | Linting and formatting reference.                                     |
| `statsmodels` Documentation | OLS and diagnostic test reference.                                    |
| `pyproject.toml`            | Authoritative dependency and tool configuration (created in Phase 7). |

## 12. Document Revision History

| Version | Date       | Changes       | Author    |
| ------- | ---------- | ------------- | --------- |
| 1.0.0   | 2026-12-27 | Initial draft | Agra Yuda |
