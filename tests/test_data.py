"""Unit tests for beta_capm_regression.data (zero live network calls)."""

from __future__ import annotations

from datetime import date
from typing import cast

import numpy as np
import pandas as pd
import pytest

import beta_capm_regression.data as data_mod


def test_normalize_tickers_deduplicates_and_uppercases() -> None:
    result = data_mod.normalize_tickers([" aapl ", "MSFT", "aapl", "nvda"])
    assert result == ["AAPL", "MSFT", "NVDA"]


@pytest.mark.parametrize(
    "tickers",
    [
        [],
        ["   ", ""],
        [f"T{i}" for i in range(11)],
    ],
)
def test_normalize_tickers_invalid_count_raises(tickers: list[str]) -> None:
    with pytest.raises(ValueError):
        data_mod.normalize_tickers(tickers)


def test_validate_date_range_rejects_non_increasing() -> None:
    with pytest.raises(ValueError, match="earlier"):
        data_mod.validate_date_range(date(2025, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError, match="earlier"):
        data_mod.validate_date_range(date(2025, 2, 1), date(2025, 1, 1))


def test_fetch_price_data_multiindex_adj_close_vs_close(
    monkeypatch: pytest.MonkeyPatch,
    multiindex_yfinance_frame: pd.DataFrame,
) -> None:
    monkeypatch.setattr(
        data_mod.yf,
        "download",
        lambda **kwargs: multiindex_yfinance_frame,
    )

    adj = data_mod.fetch_price_data(
        tickers=["AAPL", "^GSPC"],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 31),
        price_basis="Adj Close",
    )
    raw_close = data_mod.fetch_price_data(
        tickers=["AAPL", "^GSPC"],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 31),
        price_basis="Close",
    )

    assert list(adj.columns) == ["AAPL", "^GSPC"]
    assert adj.index.name == "Date"
    assert adj["AAPL"].iloc[0] == pytest.approx(100.0)
    assert raw_close["AAPL"].iloc[0] == pytest.approx(101.0)


def test_fetch_price_data_flat_single_ticker(
    monkeypatch: pytest.MonkeyPatch,
    business_dates: pd.DatetimeIndex,
) -> None:
    flat = pd.DataFrame(
        {
            "Adj Close": np.linspace(100.0, 105.0, 5),
            "Close": np.linspace(101.0, 106.0, 5),
        },
        index=business_dates[:5],
    )
    monkeypatch.setattr(data_mod.yf, "download", lambda **kwargs: flat)

    result = data_mod.fetch_price_data(
        tickers=["AAPL"],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 31),
    )
    assert list(result.columns) == ["AAPL"]
    assert result["AAPL"].iloc[0] == pytest.approx(100.0)


def test_fetch_price_data_empty_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(data_mod.yf, "download", lambda **kwargs: pd.DataFrame())
    with pytest.raises(ValueError, match="No market data"):
        data_mod.fetch_price_data(
            tickers=["BADTICKER"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 31),
        )


def test_fetch_price_data_network_error_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(**kwargs: object) -> pd.DataFrame:
        raise ConnectionError("network down")

    monkeypatch.setattr(data_mod.yf, "download", _boom)
    with pytest.raises(RuntimeError, match="Failed to download"):
        data_mod.fetch_price_data(
            tickers=["AAPL"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 31),
        )


def test_fetch_risk_free_rate_divides_percentage_points_by_100(
    monkeypatch: pytest.MonkeyPatch,
    business_dates: pd.DatetimeIndex,
) -> None:
    irx_frame = pd.DataFrame(
        {"Close": [4.50, 4.55, 4.60]},
        index=business_dates[:3],
    )
    monkeypatch.setattr(data_mod.yf, "download", lambda **kwargs: irx_frame)

    rf = data_mod.fetch_risk_free_rate(date(2024, 1, 1), date(2024, 1, 31))
    assert rf.name == "RF"
    np.testing.assert_allclose(rf.to_numpy(), [0.045, 0.0455, 0.046], atol=1e-9)


def test_resample_prices_daily_weekly_monthly(synthetic_prices: pd.DataFrame) -> None:
    daily = data_mod.resample_prices(synthetic_prices, "D")
    weekly = data_mod.resample_prices(synthetic_prices, "W")
    monthly = data_mod.resample_prices(synthetic_prices, "M")

    assert len(daily) == len(synthetic_prices)
    assert len(weekly) < len(daily)
    assert len(monthly) < len(weekly)
    assert daily is not synthetic_prices


def test_align_prices_drop_vs_ffill(business_dates: pd.DatetimeIndex) -> None:
    frame = pd.DataFrame(
        {
            "AAPL": [100.0, np.nan, 102.0, 103.0],
            "^GSPC": [4000.0, 4010.0, 4020.0, 4030.0],
        },
        index=business_dates[:4],
    )
    dropped = data_mod.align_prices(frame, "drop")
    filled = data_mod.align_prices(frame, "ffill")

    assert len(dropped) == 3
    assert len(filled) == 4
    assert filled["AAPL"].iloc[1] == pytest.approx(100.0)


def test_compute_returns_simple_and_log_match_reference(
    business_dates: pd.DatetimeIndex,
) -> None:
    prices = pd.DataFrame(
        {"AAPL": [100.0, 110.0, 121.0]},
        index=business_dates[:3],
    )
    simple = data_mod.compute_returns(prices, "simple")
    log = data_mod.compute_returns(prices, "log")

    np.testing.assert_allclose(simple["AAPL"].to_numpy(), [0.1, 0.1], atol=1e-9)
    np.testing.assert_allclose(
        log["AAPL"].to_numpy(), [np.log(1.1), np.log(1.1)], atol=1e-9
    )
    assert simple.index.name == "Date"


def test_compute_returns_log_non_positive_raises(
    business_dates: pd.DatetimeIndex,
) -> None:
    prices = pd.DataFrame({"AAPL": [100.0, 0.0, 105.0]}, index=business_dates[:3])
    with pytest.raises(ValueError, match="strictly positive"):
        data_mod.compute_returns(prices, "log")


@pytest.mark.parametrize(
    ("frequency", "periods"),
    [("D", 252), ("W", 52), ("M", 12)],
)
def test_deannualize_rate_compound_exactness(
    frequency: data_mod.Frequency, periods: int
) -> None:
    annual = 0.05
    period_rate = data_mod.deannualize_rate(annual, frequency)
    assert (1.0 + period_rate) ** periods - 1.0 == pytest.approx(annual, rel=1e-9)


def test_align_risk_free_series_manual_overrides_auto(
    synthetic_rf_annual: pd.Series,
) -> None:
    idx = pd.DatetimeIndex(synthetic_rf_annual.index[:10])
    period_rf, mean_ann = data_mod.align_risk_free_series(
        returns_index=idx,
        frequency="D",
        annual_rf_series=synthetic_rf_annual,
        manual_annual_rf=0.06,
    )
    expected = (1.0 + 0.06) ** (1.0 / 252.0) - 1.0
    assert mean_ann == pytest.approx(0.06, rel=1e-9)
    np.testing.assert_allclose(period_rf.to_numpy(), expected, atol=1e-9)


def test_align_risk_free_series_handles_bond_holidays(
    business_dates: pd.DatetimeIndex,
) -> None:
    eq_idx = business_dates[:5]
    # Simulate bond holiday on day index 2
    rf_ann = pd.Series(
        [0.04, 0.04, 0.05, 0.05],
        index=eq_idx[[0, 1, 3, 4]],
        name="RF",
    )
    period_rf, _ = data_mod.align_risk_free_series(
        returns_index=eq_idx,
        frequency="D",
        annual_rf_series=rf_ann,
    )
    assert len(period_rf) == 5
    assert period_rf.iloc[2] == pytest.approx(period_rf.iloc[1], rel=1e-9)


def test_load_aligned_dataset_fallback_when_irx_fails(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_prices: pd.DataFrame,
) -> None:
    def _fake_fetch_price_data(
        tickers: list[str],
        start_date: date,
        end_date: date,
        price_basis: data_mod.PriceBasis = "Adj Close",
    ) -> pd.DataFrame:
        return cast(pd.DataFrame, synthetic_prices[tickers]).copy()

    def _fail_rf(*args: object, **kwargs: object) -> pd.Series:
        raise RuntimeError("IRX unavailable")

    monkeypatch.setattr(data_mod, "fetch_price_data", _fake_fetch_price_data)
    monkeypatch.setattr(data_mod, "fetch_risk_free_rate", _fail_rf)

    dataset = data_mod.load_aligned_dataset(
        tickers=["AAPL", "MSFT"],
        benchmark="^GSPC",
        start_date=date(2024, 1, 2),
        end_date=date(2025, 3, 1),
    )

    assert dataset.rf_source == "fallback"
    assert dataset.annual_rf_mean == pytest.approx(0.0)
    assert dataset.warning is not None
    assert "0.0%" in dataset.warning
    assert list(dataset.asset_returns.columns) == ["AAPL", "MSFT"]
    assert dataset.benchmark_returns.name == "^GSPC"
    assert dataset.periods_per_year == 252
