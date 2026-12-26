"""Interactive Streamlit web dashboard for Beta & CAPM Regression."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

import beta_capm_regression.capm as capm_mod
import beta_capm_regression.charts as charts_mod
import beta_capm_regression.data as data_mod
import beta_capm_regression.explanations as exp_mod

_FREQ_LABELS: dict[str, data_mod.Frequency] = {
    "Daily": "D",
    "Weekly": "W",
    "Monthly": "M",
}

_CACHE_TTL_SECONDS = 3600


@st.cache_data(ttl=_CACHE_TTL_SECONDS, show_spinner=False)
def _load_data_cached(
    tickers: tuple[str, ...],
    benchmark: str,
    start_date: date,
    end_date: date,
    frequency: data_mod.Frequency,
    price_basis: data_mod.PriceBasis,
    return_type: data_mod.ReturnType,
    missing_data: data_mod.MissingDataPolicy,
    manual_annual_rf: float | None,
) -> data_mod.AlignedCAPMData:
    """Cached wrapper around ``data.load_aligned_dataset``."""
    return data_mod.load_aligned_dataset(
        tickers=tickers,
        benchmark=benchmark,
        start_date=start_date,
        end_date=end_date,
        frequency=frequency,
        price_basis=price_basis,
        return_type=return_type,
        missing_data=missing_data,
        manual_annual_rf=manual_annual_rf,
    )


def _parse_tickers(raw_input: str) -> list[str]:
    """Split comma-separated ticker input into non-empty tokens."""
    return [part.strip() for part in raw_input.split(",") if part.strip()]


def _render_sidebar() -> tuple[
    list[str],
    str,
    date,
    date,
    data_mod.Frequency,
    data_mod.PriceBasis,
    data_mod.ReturnType,
    data_mod.MissingDataPolicy,
    float | None,
]:
    """Render sidebar controls and return validated raw inputs."""
    st.sidebar.header("Model Configuration")

    raw_tickers = st.sidebar.text_input(
        "Stock Tickers (1–10, comma-separated)",
        value=", ".join(data_mod.DEFAULT_TICKERS),
        help=exp_mod.SIDEBAR_TOOLTIPS["tickers"],
    )
    benchmark = st.sidebar.text_input(
        "Market Benchmark (Rₘ)",
        value=data_mod.DEFAULT_BENCHMARK,
        help=exp_mod.SIDEBAR_TOOLTIPS["benchmark"],
    )

    today = date.today()
    default_start = today - timedelta(days=365 * 3)
    start_date = st.sidebar.date_input("Start Date", value=default_start)
    end_date = st.sidebar.date_input("End Date", value=today)

    freq_label = st.sidebar.selectbox(
        "Data Frequency",
        options=list(_FREQ_LABELS.keys()),
        index=0,
        help=exp_mod.SIDEBAR_TOOLTIPS["frequency"],
    )
    frequency = _FREQ_LABELS[freq_label]

    price_basis: data_mod.PriceBasis = st.sidebar.radio(
        "Price Basis",
        options=("Adj Close", "Close"),
        index=0,
        horizontal=True,
        help=exp_mod.SIDEBAR_TOOLTIPS["price_basis"],
    )

    missing_data: data_mod.MissingDataPolicy = st.sidebar.radio(
        "Missing Data Alignment",
        options=("drop", "ffill"),
        index=0,
        horizontal=True,
        help=exp_mod.SIDEBAR_TOOLTIPS["missing_data"],
    )

    return_type = st.sidebar.radio(
        "Return Type",
        options=("simple", "log"),
        index=0,
        horizontal=True,
        help=exp_mod.SIDEBAR_TOOLTIPS["return_type"],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Risk-Free Rate (Rf)")
    use_manual_rf = st.sidebar.toggle(
        "Manual annualized Rf override",
        value=False,
        help=exp_mod.SIDEBAR_TOOLTIPS["rf_mode"],
    )
    manual_annual_rf: float | None = None
    if use_manual_rf:
        rf_pct = st.sidebar.number_input(
            "Manual Rf (% annualized)",
            min_value=-10.0,
            max_value=50.0,
            value=4.5,
            step=0.25,
            format="%.2f",
        )
        manual_annual_rf = rf_pct / 100.0

    return (
        _parse_tickers(raw_tickers),
        benchmark.strip().upper(),
        start_date,
        end_date,
        frequency,
        price_basis,
        return_type,
        missing_data,
        manual_annual_rf,
    )


def _render_kpis(
    result: capm_mod.CAPMResult,
    dataset: data_mod.AlignedCAPMData,
) -> None:
    """Render top KPI metric cards for the focused ticker."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        label=f"{result.ticker} Beta (β)",
        value=f"{result.beta:.2f}",
        delta=result.risk_label,
        delta_color="off",
    )
    alpha_delta = "Sig. at 5%" if result.alpha_significant else "Not sig. (5%)"
    c2.metric(
        label="Alpha (Annualized)",
        value=f"{result.alpha_annual * 100:+.2f}%",
        delta=alpha_delta,
        delta_color="normal" if result.alpha_significant else "off",
    )
    c3.metric(
        label="R² (Market Share)",
        value=f"{result.r_squared * 100:.1f}%",
        delta=f"Adj: {result.adj_r_squared * 100:.1f}%",
        delta_color="off",
    )
    c4.metric(
        label="Avg. Risk-Free (Ann.)",
        value=f"{dataset.annual_rf_mean * 100:.2f}%",
        delta=f"Source: {dataset.rf_source}",
        delta_color="off",
    )
    c5.metric(
        label="Observations",
        value=f"{result.n_obs}",
        delta=f"CI: [{result.beta_ci_low:.2f}, {result.beta_ci_high:.2f}]",
        delta_color="off",
    )


def main() -> None:
    """Run the Streamlit Beta & CAPM Regression dashboard."""
    st.set_page_config(
        page_title="Beta & CAPM Regression",
        page_icon="📈",
        layout="wide",
    )

    st.title("Beta & CAPM Regression")
    st.caption(exp_mod.APP_SUBTITLE)

    (
        raw_tickers,
        benchmark,
        start_date,
        end_date,
        frequency,
        price_basis,
        return_type,
        missing_data,
        manual_annual_rf,
    ) = _render_sidebar()

    try:
        tickers = data_mod.normalize_tickers(raw_tickers)
        data_mod.validate_date_range(start_date, end_date)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if return_type == "log":
        st.info(exp_mod.LOG_RETURN_CAVEAT)

    if manual_annual_rf is None:
        xm_warning = exp_mod.cross_market_rf_warning(benchmark)
        if xm_warning:
            st.warning(xm_warning)

    with st.spinner("Fetching market data & fitting CAPM regressions..."):
        try:
            dataset = _load_data_cached(
                tickers=tuple(tickers),
                benchmark=benchmark,
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                price_basis=price_basis,
                return_type=return_type,
                missing_data=missing_data,
                manual_annual_rf=manual_annual_rf,
            )
            results = capm_mod.run_multi_capm(
                asset_returns=dataset.asset_returns,
                benchmark_returns=dataset.benchmark_returns,
                rf_period_returns=dataset.rf_period_returns,
                periods_per_year=dataset.periods_per_year,
                annual_rf_mean=dataset.annual_rf_mean,
                return_type=return_type,
            )
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
            st.stop()

    if dataset.warning:
        st.warning(dataset.warning)

    ticker_list = list(results.keys())
    if len(ticker_list) > 1:
        focus_ticker = st.selectbox(
            "Focused ticker for KPI cards, scatter plot & diagnostics",
            options=ticker_list,
            index=0,
        )
    else:
        focus_ticker = ticker_list[0]

    focused = results[focus_ticker]
    _render_kpis(focused, dataset)

    with st.expander("Plain-English Takeaway", expanded=True):
        st.markdown(f"- {exp_mod.interpret_beta(focused)}")
        st.markdown(f"- {exp_mod.interpret_alpha(focused)}")
        st.markdown(f"- {exp_mod.interpret_r_squared(focused)}")

    tab_overview, tab_rolling, tab_sml, tab_diag = st.tabs(
        [
            "Overview & Scatter",
            "Rolling Beta",
            "Security Market Line (SML)",
            "Residual Diagnostics",
        ]
    )

    with tab_overview:
        st.plotly_chart(
            charts_mod.build_capm_scatter_figure(focused),
            width="stretch",
        )
        with st.expander("How to read this scatter plot"):
            st.markdown(exp_mod.SECTION_GUIDES["scatter"])

        st.subheader("Multi-Ticker CAPM Summary")
        summary_df = capm_mod.summarize_capm_results(results)
        st.dataframe(
            summary_df.style.format(
                {
                    "Beta": "{:.3f}",
                    "Beta 95% CI Low": "{:.3f}",
                    "Beta 95% CI High": "{:.3f}",
                    "Alpha (Period)": "{:+.4%}",
                    "Alpha (Annualized)": "{:+.2%}",
                    "Alpha p-value": "{:.4f}",
                    "Beta p-value": "{:.4f}",
                    "R^2": "{:.3f}",
                    "Adj R^2": "{:.3f}",
                    "Residual Vol (Ann.)": "{:.2%}",
                    "Realized Return (Ann.)": "{:+.2%}",
                    "CAPM Expected (Ann.)": "{:+.2%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab_rolling:
        max_win = len(dataset.asset_returns)
        default_win = min(
            capm_mod.DEFAULT_ROLLING_WINDOWS[frequency],
            max_win,
        )
        if max_win < capm_mod.MIN_ROLLING_WINDOW:
            st.warning(
                f"Need at least {capm_mod.MIN_ROLLING_WINDOW} observations "
                "for rolling Beta. Widen the date range or use higher frequency."
            )
        else:
            window = st.slider(
                "Rolling window (observations)",
                min_value=capm_mod.MIN_ROLLING_WINDOW,
                max_value=max_win,
                value=max(capm_mod.MIN_ROLLING_WINDOW, default_win),
                help=exp_mod.SIDEBAR_TOOLTIPS["rolling_window"],
            )
            try:
                rolling_df = capm_mod.compute_rolling_beta(
                    asset_returns=dataset.asset_returns,
                    benchmark_returns=dataset.benchmark_returns,
                    rf_period_returns=dataset.rf_period_returns,
                    window=window,
                )
                static_map = {t: r.beta for t, r in results.items()}
                st.plotly_chart(
                    charts_mod.build_rolling_beta_figure(
                        rolling_betas=rolling_df,
                        benchmark=benchmark,
                        static_betas=static_map,
                    ),
                    width="stretch",
                )
            except ValueError as exc:
                st.warning(str(exc))
        with st.expander("How to read Rolling Beta"):
            st.markdown(exp_mod.SECTION_GUIDES["rolling_beta"])

    with tab_sml:
        sml = capm_mod.compute_sml_data(
            results=results,
            benchmark_returns=dataset.benchmark_returns,
            annual_rf_mean=dataset.annual_rf_mean,
            periods_per_year=dataset.periods_per_year,
            return_type=return_type,
        )
        st.plotly_chart(charts_mod.build_sml_figure(sml), width="stretch")
        m1, m2, m3 = st.columns(3)
        m1.metric("Annualized Rf (Sample Avg.)", f"{sml.annual_rf * 100:.2f}%")
        m2.metric(
            f"Annualized {benchmark} Return",
            f"{sml.annual_market_return * 100:+.2f}%",
        )
        m3.metric("Market Risk Premium", f"{sml.market_risk_premium * 100:+.2f}%")
        with st.expander("How to read the Security Market Line"):
            st.markdown(exp_mod.SECTION_GUIDES["sml"])

    with tab_diag:
        st.info(exp_mod.interpret_jarque_bera(focused))
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(
                charts_mod.build_residuals_vs_fitted_figure(focused),
                width="stretch",
            )
        with d2:
            st.plotly_chart(
                charts_mod.build_residuals_histogram_figure(focused),
                width="stretch",
            )
        with st.expander("How to read residual diagnostics"):
            st.markdown(exp_mod.SECTION_GUIDES["diagnostics"])

    with st.expander("Mathematical Methodology & Formulas"):
        st.markdown(exp_mod.FORMULA_REFERENCE_MD)

    st.caption(
        "Educational & analytical tool only—not investment advice. "
        "Data sourced via Yahoo Finance (`yfinance`)."
    )


if __name__ == "__main__":
    main()
