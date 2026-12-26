"""Plotly figure builders for Beta & CAPM Regression.

Contains zero ``streamlit`` or ``yfinance`` dependencies. Every builder returns
a standalone ``plotly.graph_objects.Figure`` suitable for interactive display
or programmatic reuse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import t as student_t

from beta_capm_regression.capm import CAPMResult, SMLData

_TEMPLATE = "plotly_white"
_PRIMARY_COLOR = "#1f77b4"
_LINE_COLOR = "#d62728"
_BAND_FILL = "rgba(214, 39, 40, 0.14)"
_REF_COLOR = "#6c757d"

_RISK_MARKERS: dict[str, str] = {
    "Defensive": "square",
    "Market-Like": "circle",
    "Aggressive": "diamond",
}

_RISK_COLORS: dict[str, str] = {
    "Defensive": "#2ca02c",
    "Market-Like": "#1f77b4",
    "Aggressive": "#d62728",
}


def build_capm_scatter_figure(result: CAPMResult) -> go.Figure:
    """Build excess-return scatter plot with OLS line and 95% confidence band."""
    x = result.market_excess.to_numpy(dtype=float) * 100.0
    y = result.asset_excess.to_numpy(dtype=float) * 100.0
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in result.asset_excess.index]

    x_grid = np.linspace(float(x.min()), float(x.max()), 100)
    alpha_pct = result.alpha_period * 100.0
    y_fit = alpha_pct + result.beta * x_grid

    # Exact 95% confidence band for the mean OLS regression line
    n = result.n_obs
    x_mean = float(np.mean(x))
    s_xx = float(np.sum((x - x_mean) ** 2))
    res_vol_pct = result.residual_vol_period * 100.0
    t_crit = float(student_t.ppf(0.975, df=max(n - 2, 1)))

    if s_xx > 0.0:
        se_line = res_vol_pct * np.sqrt((1.0 / n) + ((x_grid - x_mean) ** 2) / s_xx)
    else:
        se_line = np.zeros_like(x_grid)

    y_upper = y_fit + t_crit * se_line
    y_lower = y_fit - t_crit * se_line

    fig = go.Figure()

    # 95% CI band
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_grid, x_grid[::-1]]),
            y=np.concatenate([y_upper, y_lower[::-1]]),
            fill="toself",
            fillcolor=_BAND_FILL,
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="95% CI Band",
        )
    )

    # Observed excess return pairs
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name=f"{result.ticker} Excess Returns",
            marker=dict(size=6, color=_PRIMARY_COLOR, opacity=0.65),
            customdata=dates,
            hovertemplate=(
                "<b>Date:</b> %{customdata}<br>"
                f"<b>{result.benchmark} Excess:</b> %{{x:.2f}}%<br>"
                f"<b>{result.ticker} Excess:</b> %{{y:.2f}}%<extra></extra>"
            ),
        )
    )

    # Fitted OLS line
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=y_fit,
            mode="lines",
            name=f"OLS Fit (β = {result.beta:.2f})",
            line=dict(color=_LINE_COLOR, width=2.5),
            hovertemplate=(
                "<b>Market Excess:</b> %{x:.2f}%<br>"
                "<b>Fitted Asset Excess:</b> %{y:.2f}%<extra></extra>"
            ),
        )
    )

    fig.add_hline(y=0, line_dash="dot", line_color=_REF_COLOR, line_width=1)
    fig.add_vline(x=0, line_dash="dot", line_color=_REF_COLOR, line_width=1)

    eq_text = (
        f"y = {alpha_pct:+.3f}% + {result.beta:.2f}x<br>"
        f"R² = {result.r_squared:.3f} | n = {result.n_obs}"
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.98,
        xanchor="left",
        yanchor="top",
        text=eq_text,
        showarrow=False,
        align="left",
        bgcolor="rgba(128,128,128,0.12)",
        bordercolor="rgba(128,128,128,0.35)",
        borderwidth=1,
        font=dict(size=12),
    )

    fig.update_layout(
        template=_TEMPLATE,
        title=f"{result.ticker} vs. {result.benchmark} — CAPM Excess-Return Regression",
        xaxis_title=f"{result.benchmark} Excess Return (%)",
        yaxis_title=f"{result.ticker} Excess Return (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=55, r=25, t=70, b=55),
    )
    return fig


def build_rolling_beta_figure(
    rolling_betas: pd.DataFrame,
    benchmark: str,
    static_betas: dict[str, float] | None = None,
) -> go.Figure:
    """Build interactive rolling Beta line chart with β = 1.0 reference line."""
    fig = go.Figure()

    for col in rolling_betas.columns:
        ticker = str(col)
        series = rolling_betas[col].dropna()
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.to_numpy(dtype=float),
                mode="lines",
                name=ticker,
                hovertemplate=(
                    f"<b>{ticker}</b><br>"
                    "<b>Date:</b> %{x|%Y-%m-%d}<br>"
                    "<b>Rolling β:</b> %{y:.2f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color=_REF_COLOR,
        line_width=1.5,
        annotation_text="Market β = 1.0",
        annotation_position="top left",
    )

    if static_betas and len(rolling_betas.columns) == 1:
        only_ticker = str(rolling_betas.columns[0])
        if only_ticker in static_betas:
            static_val = static_betas[only_ticker]
            fig.add_hline(
                y=static_val,
                line_dash="dot",
                line_color=_LINE_COLOR,
                line_width=1.2,
                annotation_text=f"Full-Sample β = {static_val:.2f}",
                annotation_position="bottom left",
            )

    fig.update_layout(
        template=_TEMPLATE,
        title=f"Rolling Beta Over Time vs. {benchmark}",
        xaxis_title="Date",
        yaxis_title="Rolling Beta (β)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=55, r=25, t=70, b=55),
    )
    return fig


def build_sml_figure(sml: SMLData) -> go.Figure:
    """Build Security Market Line (SML) chart
    comparing realized vs. expected returns.
    """
    fig = go.Figure()

    # Theoretical SML line
    fig.add_trace(
        go.Scatter(
            x=sml.line_betas,
            y=sml.line_expected_returns * 100.0,
            mode="lines",
            name="Theoretical SML",
            line=dict(color=_REF_COLOR, width=2, dash="dash"),
            hovertemplate=(
                "<b>Beta:</b> %{x:.2f}<br>"
                "<b>CAPM Expected:</b> %{y:.2f}%<extra></extra>"
            ),
        )
    )

    # Group markers by risk_label so shapes + colors communicate risk clearly
    for label in ("Defensive", "Market-Like", "Aggressive"):
        subset = sml.points[sml.points["risk_label"] == label]
        if subset.empty:
            continue
        custom = np.column_stack(
            [
                np.asarray(subset["ticker"]),
                np.asarray(subset["expected_return_annual"], dtype=float) * 100.0,
                np.asarray(subset["sml_spread"], dtype=float) * 100.0,
            ]
        )
        fig.add_trace(
            go.Scatter(
                x=np.asarray(subset["beta"], dtype=float),
                y=np.asarray(subset["realized_return_annual"], dtype=float) * 100.0,
                mode="markers+text",
                name=label,
                text=subset["ticker"].tolist(),
                textposition="top center",
                marker=dict(
                    size=11,
                    symbol=_RISK_MARKERS[label],
                    color=_RISK_COLORS[label],
                    line=dict(width=1, color="white"),
                ),
                customdata=custom,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + label + ")<br>"
                    "<b>Beta:</b> %{x:.2f}<br>"
                    "<b>Realized (Ann.):</b> %{y:.2f}%<br>"
                    "<b>CAPM Expected (Ann.):</b> %{customdata[1]:.2f}%<br>"
                    "<b>Spread vs. SML:</b> %{customdata[2]:+.2f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        template=_TEMPLATE,
        title=("Security Market Line (SML) — Annualized Realized Return vs. Beta"),
        xaxis_title="Estimated Beta (β)",
        yaxis_title="Annualized Return (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=55, r=25, t=70, b=55),
    )
    return fig


def build_residuals_vs_fitted_figure(result: CAPMResult) -> go.Figure:
    """Build residuals vs. fitted excess-returns scatter plot for OLS diagnostics."""
    fitted_pct = result.fitted_values.to_numpy(dtype=float) * 100.0
    resid_pct = result.residuals.to_numpy(dtype=float) * 100.0
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in result.residuals.index]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fitted_pct,
            y=resid_pct,
            mode="markers",
            name="Residuals",
            marker=dict(size=6, color=_PRIMARY_COLOR, opacity=0.65),
            customdata=dates,
            hovertemplate=(
                "<b>Date:</b> %{customdata}<br>"
                "<b>Fitted Excess:</b> %{x:.2f}%<br>"
                "<b>Residual:</b> %{y:.2f}%<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=_LINE_COLOR, line_width=1.5)

    fig.update_layout(
        template=_TEMPLATE,
        title=f"{result.ticker} — Residuals vs. Fitted Values",
        xaxis_title="Fitted Excess Return (%)",
        yaxis_title="Residual (%)",
        margin=dict(l=55, r=25, t=60, b=55),
    )
    return fig


def build_residuals_histogram_figure(result: CAPMResult) -> go.Figure:
    """Build histogram of regression residuals for normality inspection."""
    resid_pct = result.residuals.to_numpy(dtype=float) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=resid_pct,
            nbinsx=30,
            name="Residuals",
            marker_color=_PRIMARY_COLOR,
            opacity=0.8,
            hovertemplate="Residual Bin: %{x:.2f}%<br>Count: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=_LINE_COLOR,
        line_width=1.5,
        annotation_text="Zero",
        annotation_position="top right",
    )

    fig.update_layout(
        template=_TEMPLATE,
        title=f"{result.ticker} — Residual Distribution",
        xaxis_title="Residual (%)",
        yaxis_title="Frequency",
        bargap=0.05,
        margin=dict(l=55, r=25, t=60, b=55),
    )
    return fig
