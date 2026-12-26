"""Market data retrieval, calendar alignment, return calculation, and Rf utilities.

This module isolates all ``yfinance`` API interactions and contains zero
UI or plotting dependencies (no ``streamlit`` or ``plotly`` imports).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal, cast, overload

import numpy as np
import pandas as pd
import yfinance as yf

Frequency = Literal["D", "W", "M"]
PriceBasis = Literal["Adj Close", "Close"]
ReturnType = Literal["simple", "log"]
MissingDataPolicy = Literal["drop", "ffill"]
RiskFreeSource = Literal["auto", "manual", "fallback"]

DEFAULT_TICKERS: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "JPM", "XOM")
DEFAULT_BENCHMARK: str = "^GSPC"
RISK_FREE_TICKER: str = "^IRX"
MIN_TICKERS: int = 1
MAX_TICKERS: int = 10

ANNUALIZATION_FACTORS: dict[Frequency, int] = {
    "D": 252,
    "W": 52,
    "M": 12,
}

_RESAMPLE_RULES: dict[Frequency, str] = {
    "W": "W-FRI",
    "M": "ME",
}


@dataclass(frozen=True)
class AlignedCAPMData:
    """Aligned return series and risk-free rate metadata ready for OLS CAPM."""

    asset_returns: pd.DataFrame
    benchmark_returns: pd.Series
    rf_period_returns: pd.Series
    rf_source: RiskFreeSource
    annual_rf_mean: float
    periods_per_year: int
    warning: str | None = None


def normalize_tickers(tickers: Sequence[str]) -> list[str]:
    """Strip, uppercase, deduplicate, and validate equity ticker count (1-10).

    Args:
        tickers: Raw sequence of ticker symbols.

    Returns:
        Deduplicated list of uppercase ticker symbols preserving order.

    Raises:
        ValueError: If fewer than ``MIN_TICKERS`` or more than ``MAX_TICKERS``
            valid tickers remain.
    """
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in tickers:
        symbol = raw.strip().upper()
        if symbol and symbol not in seen:
            seen.add(symbol)
            normalized.append(symbol)

    if len(normalized) < MIN_TICKERS:
        raise ValueError(f"Provide at least {MIN_TICKERS} valid stock ticker.")
    if len(normalized) > MAX_TICKERS:
        raise ValueError(
            f"Too many tickers ({len(normalized)}). Maximum allowed is {MAX_TICKERS}."
        )
    return normalized


def validate_date_range(start_date: date, end_date: date) -> None:
    """Validate that ``start_date`` strictly precedes ``end_date``.

    Raises:
        ValueError: If ``start_date >= end_date``.
    """
    if start_date >= end_date:
        raise ValueError(
            f"Start date ({start_date}) must be earlier than end date ({end_date})."
        )


def _normalize_datetime_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure a sorted, timezone-naive DatetimeIndex named 'Date'."""
    out = frame.copy()
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    return out.sort_index()


def _extract_price_frame(
    raw: pd.DataFrame,
    tickers: Sequence[str],
    price_basis: PriceBasis,
) -> pd.DataFrame:
    """Extract a clean ``(Date, ticker)`` price DataFrame from yfinance output.

    Handles both single-ticker flat columns and multi-ticker ``MultiIndex``
    columns regardless of level ordering.
    """
    if raw.empty:
        raise ValueError(f"No market data returned for tickers: {', '.join(tickers)}.")

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = set(raw.columns.get_level_values(0))
        level_1 = set(raw.columns.get_level_values(1))
        if price_basis in level_0:
            prices = raw[price_basis].copy()
        elif price_basis in level_1:
            prices = raw.xs(price_basis, axis=1, level=1).copy()
        else:
            raise ValueError(
                f"Price basis '{price_basis}' not found in downloaded data."
            )
    else:
        if price_basis not in raw.columns:
            raise ValueError(
                f"Price basis '{price_basis}' not found in downloaded data."
            )
        prices = raw[[price_basis]].copy()
        prices.columns = [tickers[0]]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Keep only requested tickers that actually returned data
    available = [t for t in tickers if t in prices.columns]
    if not available:
        raise ValueError(
            f"None of the requested tickers returned data: {', '.join(tickers)}."
        )
    prices = prices[available].apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(axis=1, how="all")
    if prices.empty:
        raise ValueError(
            f"All downloaded prices are missing for: {', '.join(tickers)}."
        )

    return _normalize_datetime_index(cast(pd.DataFrame, prices))


def fetch_price_data(
    tickers: Sequence[str],
    start_date: date,
    end_date: date,
    price_basis: PriceBasis = "Adj Close",
) -> pd.DataFrame:
    """Fetch historical prices for one or more tickers via ``yfinance``.

    Args:
        tickers: Ticker symbols to download.
        start_date: Inclusive start date.
        end_date: Inclusive end date.
        price_basis: ``"Adj Close"`` or raw ``"Close"``.

    Returns:
        DataFrame with sorted, tz-naive ``DatetimeIndex`` named ``Date`` and
        one numeric column per ticker.

    Raises:
        ValueError: On invalid inputs or missing price data.
        RuntimeError: If the ``yfinance`` download raises an unexpected error.
    """
    validate_date_range(start_date, end_date)
    cleaned = [t.strip().upper() for t in tickers if t.strip()]
    if not cleaned:
        raise ValueError("Provide at least one ticker symbol to fetch.")

    # yfinance treats `end` as exclusive; add 1 day for inclusive semantics.
    exclusive_end = end_date + timedelta(days=1)
    try:
        raw = yf.download(
            tickers=cleaned if len(cleaned) > 1 else cleaned[0],
            start=start_date.isoformat(),
            end=exclusive_end.isoformat(),
            auto_adjust=False,
            progress=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download price data via yfinance: {exc}"
        ) from exc

    if raw is None:
        raise ValueError(f"No market data returned for tickers: {', '.join(cleaned)}.")

    return _extract_price_frame(raw, cleaned, price_basis)


def fetch_risk_free_rate(
    start_date: date,
    end_date: date,
    ticker: str = RISK_FREE_TICKER,
) -> pd.Series:
    """Fetch annualized risk-free yield series via ``yfinance`` as decimal values.

    Yahoo Finance quotes ``^IRX`` in annualized percentage points (e.g., ``4.5``
    means 4.5% annualized). This function divides values by ``100.0`` so callers
    receive decimal annualized rates (e.g., ``0.045``).

    Returns:
        Series indexed by ``Date`` named ``"RF"`` with decimal annualized yields.

    Raises:
        RuntimeError: If ``yfinance`` fails or returns no valid observations.
    """
    validate_date_range(start_date, end_date)
    try:
        prices = fetch_price_data(
            tickers=[ticker],
            start_date=start_date,
            end_date=end_date,
            price_basis="Close",
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to fetch risk-free rate proxy '{ticker}': {exc}"
        ) from exc

    rf_series = (prices.iloc[:, 0] / 100.0).dropna()
    if rf_series.empty:
        raise RuntimeError(
            f"Risk-free rate proxy '{ticker}' returned no valid observations."
        )
    rf_series.name = "RF"
    return rf_series


def resample_prices(
    prices: pd.DataFrame,
    frequency: Frequency = "D",
) -> pd.DataFrame:
    """Resample price observations to Daily, Weekly, or Monthly frequency.

    Args:
        prices: Price DataFrame indexed by ``Date``.
        frequency: ``"D"`` (daily), ``"W"`` (Friday close), or ``"M"`` (month-end).

    Returns:
        New resampled price DataFrame without mutating the input.
    """
    if frequency not in ANNUALIZATION_FACTORS:
        raise ValueError(
            f"Unsupported frequency '{frequency}'. Expected one of 'D', 'W', 'M'."
        )
    out = prices.copy()
    if frequency == "D":
        return out
    return out.resample(_RESAMPLE_RULES[frequency]).last().dropna(how="all")


def align_prices(
    prices: pd.DataFrame,
    missing_data: MissingDataPolicy = "drop",
) -> pd.DataFrame:
    """Align price dates across columns according to ``missing_data`` policy.

    Args:
        prices: Price DataFrame with tickers as columns.
        missing_data: ``"drop"`` removes any row with missing values (inner join);
            ``"ffill"`` forward-fills missing prices then drops leading NaNs.

    Returns:
        Clean, aligned DataFrame without mutating the caller's input.
    """
    if missing_data not in ("drop", "ffill"):
        raise ValueError(
            f"Unsupported missing-data policy '{missing_data}'. "
            "Expected 'drop' or 'ffill'."
        )

    out = prices.copy().sort_index()
    if missing_data == "drop":
        out = out.dropna(how="any")
    else:
        out = out.ffill().dropna(how="any")

    if out.empty:
        raise ValueError(
            "No overlapping price dates remain after applying missing-data alignment."
        )
    return out


def compute_returns(
    prices: pd.DataFrame,
    return_type: ReturnType = "simple",
) -> pd.DataFrame:
    """Compute period returns in the standardized ``(Date, ticker)`` table shape.

    Args:
        prices: Aligned price DataFrame indexed by ``Date``.
        return_type: ``"simple"`` (:math:`P_t / P_{t-1} - 1`) or
            ``"log"`` (:math:`\\ln(P_t / P_{t-1})`).

    Returns:
        Returns DataFrame indexed by ``Date`` with leading NaN row removed.
    """
    if return_type not in ("simple", "log"):
        raise ValueError(
            f"Unsupported return type '{return_type}'. Expected 'simple' or 'log'."
        )
    if len(prices) < 2:
        raise ValueError("At least two price observations are required for returns.")

    if return_type == "simple":
        returns = prices.pct_change()
    else:
        if (prices <= 0).any().any():
            raise ValueError(
                "Log returns require strictly positive prices for all tickers."
            )
        ratio = prices / prices.shift(1)
        returns = pd.DataFrame(
            np.log(ratio.to_numpy(dtype=float)),
            index=prices.index,
            columns=prices.columns,
        )

    returns = returns.dropna(how="all")
    returns.index.name = "Date"
    return returns


@overload
def deannualize_rate(annual_rate: float, frequency: Frequency = "D") -> float: ...


@overload
def deannualize_rate(
    annual_rate: pd.Series, frequency: Frequency = "D"
) -> pd.Series: ...


def deannualize_rate(
    annual_rate: float | pd.Series,
    frequency: Frequency = "D",
) -> float | pd.Series:
    """Convert annualized decimal rate(s) to period rate using compounding.

    Formula:
        ``r_period = (1 + y_annual) ** (1 / N) - 1`` where ``N in {252, 52, 12}``.
    """
    if frequency not in ANNUALIZATION_FACTORS:
        raise ValueError(
            f"Unsupported frequency '{frequency}'. Expected one of 'D', 'W', 'M'."
        )
    periods = ANNUALIZATION_FACTORS[frequency]

    if isinstance(annual_rate, pd.Series):
        if (annual_rate <= -1.0).any():
            raise ValueError("Annualized risk-free rate must be greater than -100%.")
        return (1.0 + annual_rate) ** (1.0 / periods) - 1.0

    if annual_rate <= -1.0:
        raise ValueError("Annualized risk-free rate must be greater than -100%.")
    return float((1.0 + annual_rate) ** (1.0 / periods) - 1.0)


def align_risk_free_series(
    returns_index: pd.DatetimeIndex,
    frequency: Frequency,
    annual_rf_series: pd.Series | None = None,
    manual_annual_rf: float | None = None,
) -> tuple[pd.Series, float]:
    """Align annualized risk-free rate onto ``returns_index`` and de-annualize.

    When ``manual_annual_rf`` is provided (decimal, e.g., ``0.045`` for 4.5%), it
    supersedes ``annual_rf_series``. Otherwise ``annual_rf_series`` is forward-filled
    across bond-market holidays onto ``returns_index`` (with backfill only for
    leading dates prior to the first available yield observation).

    Returns:
        Tuple of ``(period_rf_series, mean_annual_rf_decimal)``.
    """
    if manual_annual_rf is not None:
        period_rf = deannualize_rate(float(manual_annual_rf), frequency)
        aligned_period = pd.Series(period_rf, index=returns_index, name="RF")
        return aligned_period, float(manual_annual_rf)

    if annual_rf_series is None or annual_rf_series.empty:
        raise ValueError(
            "Either 'manual_annual_rf' or a non-empty 'annual_rf_series' is required."
        )

    clean_rf = annual_rf_series.copy().dropna().sort_index()
    combined_index = returns_index.union(clean_rf.index).sort_values()
    aligned_annual = clean_rf.reindex(combined_index).ffill().bfill()
    aligned_annual = aligned_annual.reindex(returns_index)
    aligned_period = deannualize_rate(aligned_annual, frequency)
    aligned_period.name = "RF"
    return aligned_period, float(aligned_annual.mean())


def load_aligned_dataset(
    tickers: Sequence[str],
    benchmark: str,
    start_date: date,
    end_date: date,
    frequency: Frequency = "D",
    price_basis: PriceBasis = "Adj Close",
    return_type: ReturnType = "simple",
    missing_data: MissingDataPolicy = "drop",
    manual_annual_rf: float | None = None,
    risk_free_ticker: str = RISK_FREE_TICKER,
) -> AlignedCAPMData:
    """Fetch, align, and return a complete CAPM dataset ready for OLS regression.

    If ``manual_annual_rf`` is ``None``, attempts to auto-fetch ``^IRX`` via
    ``yfinance``. On fetch failure, falls back cleanly to ``0.0%`` and records
    an actionable warning message in ``AlignedCAPMData.warning``.
    """
    stock_tickers = normalize_tickers(tickers)
    bench_symbol = benchmark.strip().upper()
    if not bench_symbol:
        raise ValueError("Benchmark ticker cannot be empty.")

    all_symbols = list(dict.fromkeys([*stock_tickers, bench_symbol]))
    raw_prices = fetch_price_data(
        tickers=all_symbols,
        start_date=start_date,
        end_date=end_date,
        price_basis=price_basis,
    )

    missing_stocks = [t for t in stock_tickers if t not in raw_prices.columns]
    if missing_stocks:
        raise ValueError(
            f"No price data returned for ticker(s): {', '.join(missing_stocks)}."
        )
    if bench_symbol not in raw_prices.columns:
        raise ValueError(f"No price data returned for benchmark '{bench_symbol}'.")

    resampled = resample_prices(raw_prices, frequency=frequency)
    aligned_prices = align_prices(resampled, missing_data=missing_data)
    all_returns = compute_returns(aligned_prices, return_type=return_type)

    asset_returns = cast(pd.DataFrame, all_returns[stock_tickers]).copy()
    benchmark_returns = cast(pd.Series, all_returns[bench_symbol]).copy()
    benchmark_returns.name = bench_symbol

    warning: str | None = None
    rf_source: RiskFreeSource
    annual_rf_series: pd.Series | None = None
    effective_manual_rf = manual_annual_rf

    if manual_annual_rf is not None:
        rf_source = "manual"
    else:
        try:
            annual_rf_series = fetch_risk_free_rate(
                start_date=start_date,
                end_date=end_date,
                ticker=risk_free_ticker,
            )
            rf_source = "auto"
        except RuntimeError as exc:
            rf_source = "fallback"
            effective_manual_rf = 0.0
            warning = (
                f"Could not auto-fetch risk-free rate '{risk_free_ticker}' ({exc}). "
                "Defaulting to 0.0% annualized—enable manual override to set a "
                "custom rate."
            )

    rf_period, annual_rf_mean = align_risk_free_series(
        returns_index=pd.DatetimeIndex(all_returns.index),
        frequency=frequency,
        annual_rf_series=annual_rf_series,
        manual_annual_rf=effective_manual_rf,
    )

    return AlignedCAPMData(
        asset_returns=asset_returns,
        benchmark_returns=benchmark_returns,
        rf_period_returns=rf_period,
        rf_source=rf_source,
        annual_rf_mean=annual_rf_mean,
        periods_per_year=ANNUALIZATION_FACTORS[frequency],
        warning=warning,
    )
