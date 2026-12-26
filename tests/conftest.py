"""Shared deterministic pytest fixtures for Beta & CAPM Regression tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def business_dates() -> pd.DatetimeIndex:
    """Return 300 business days starting 2024-01-02."""
    return pd.bdate_range("2024-01-02", periods=300, name="Date")


@pytest.fixture
def synthetic_prices(business_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return deterministic positive price series for AAPL, MSFT, and ^GSPC."""
    rng = np.random.default_rng(42)
    market_ret = rng.normal(loc=0.0005, scale=0.01, size=len(business_dates))
    aapl_ret = 0.0002 + 1.3 * market_ret + rng.normal(0.0, 0.005, len(business_dates))
    msft_ret = 0.0001 + 0.9 * market_ret + rng.normal(0.0, 0.004, len(business_dates))

    return pd.DataFrame(
        {
            "AAPL": 150.0 * np.cumprod(1.0 + aapl_ret),
            "MSFT": 350.0 * np.cumprod(1.0 + msft_ret),
            "^GSPC": 4700.0 * np.cumprod(1.0 + market_ret),
        },
        index=business_dates,
    )


@pytest.fixture
def synthetic_rf_annual(business_dates: pd.DatetimeIndex) -> pd.Series:
    """Return synthetic ^IRX annualized yield series in decimal form (~4.5%)."""
    values = np.linspace(0.042, 0.048, len(business_dates))
    return pd.Series(values, index=business_dates, name="RF")


@pytest.fixture
def multiindex_yfinance_frame(business_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return a MultiIndex DataFrame mimicking yfinance.download output."""
    idx = business_dates[:10]
    cols = pd.MultiIndex.from_product(
        [["Adj Close", "Close"], ["AAPL", "^GSPC"]],
        names=["Price", "Ticker"],
    )
    data = np.array(
        [[100 + i, 4000 + 10 * i, 101 + i, 4000 + 10 * i] for i in range(len(idx))],
        dtype=float,
    )
    return pd.DataFrame(data, index=idx, columns=cols)
