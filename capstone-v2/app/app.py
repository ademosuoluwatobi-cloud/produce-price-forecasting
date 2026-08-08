"""
app.py — Produce Price Forecasting
==================================
Streamlit interface over the capstone forecasting models.

Run locally from the repository root:

    streamlit run app/app.py

This file is deliberately thin. All forecasting logic lives in forecast_core.py
and all training happens in export_artifacts.py, so this module is only ever
concerned with presentation. If you find yourself writing a feature calculation
in here, it belongs in forecast_core.py instead — that separation is what keeps
the app and the notebook computing the same thing.

Author: Oluwatobi Ademosu — 3MTT Data Science NextGen Cohort 1
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_core import (  # noqa: E402
    MAX_HORIZON, backtest_series, forecast_forward,
)

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "models" / "app_bundle.joblib"

# Palette: deep market green against warm paper. Chosen to sit alongside the
# charts without competing with them.
INK = "#1A1A17"
GREEN = "#1F6F5C"
CLAY = "#9C5A3C"
MUTED = "#6B6B62"
BAND = "#BFD8CF"

st.set_page_config(
    page_title="Produce Price Forecasting — Nigeria",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A small amount of CSS, used only to tighten the header and give the numbers
# a tabular face. Everything else is left to the Streamlit theme.
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.5rem; max-width: 1180px; }
      h1, h2, h3 { letter-spacing: -0.015em; }
      [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
      .lede { color: #6B6B62; font-size: 1.02rem; line-height: 1.55; max-width: 62ch; }
      .rule { border-top: 1px solid #DCD9D0; margin: 1.4rem 0 1.1rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading forecasting models…")
def load_bundle() -> dict:
    """Load the trained bundle once and keep it in memory across re-runs.

    Streamlit re-executes this whole script on every widget interaction, so
    without caching the models would be deserialised on every slider move.
    """
    if not BUNDLE_PATH.exists():
        st.error(
            f"No model bundle found at `{BUNDLE_PATH.relative_to(ROOT)}`.\n\n"
            "Build it first, from the repository root:\n\n"
            "```bash\npython app/export_artifacts.py\n```"
        )
        st.stop()
    return joblib.load(BUNDLE_PATH)


bundle = load_bundle()
history = bundle["history"]
meta = bundle["meta"]


# ---------------------------------------------------------------------------
# Sidebar — the forecast request
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Forecast settings")

    market = st.selectbox("Market", meta["markets"], index=0)
    commodity = st.selectbox("Commodity", meta["commodities"], index=0)
    weeks = st.slider(
        "Weeks ahead", min_value=1, max_value=MAX_HORIZON, value=8,
        help="Each horizon uses a model trained specifically for that lead time.",
    )
    quantity = st.number_input(
        "Consignment size (kg)", min_value=1, max_value=100_000, value=500, step=50,
        help="Used to translate the error margin into money.",
    )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.caption(
        f"Trained on {len(history):,} weekly observations, "
        f"{meta['train_window'].split(' to ')[0]} to {history.date.max().date()}. "
        "Prices are synthetic — see the About tab."
    )


series = history[(history.market == market) & (history.commodity == commodity)]
last_date = series.date.max()
last_price = float(series.loc[series.date == last_date, "price"].iloc[0])

spec = bundle["horizons"][weeks]
model_mae = spec["metrics"]["mae"]
naive_mae = spec["naive_metrics"]["mae"]
skill = spec["skill_vs_naive"]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Produce price forecasting")
st.markdown(
    '<p class="lede">Retail price forecasts for perishable produce across four '
    "Nigerian market centres, one to twelve weeks ahead — with the margin of error "
    "stated up front, and measured against the rule most traders already use.</p>",
    unsafe_allow_html=True,
)

tab_forecast, tab_backtest, tab_performance, tab_about = st.tabs(
    ["Forecast", "Track record", "Model performance", "About"]
)


# ---------------------------------------------------------------------------
# Tab 1 — Forecast
# ---------------------------------------------------------------------------
with tab_forecast:
    forecast = forecast_forward(history, bundle, market, commodity, weeks)

    if forecast.empty:
        st.warning("Not enough history for this series to support a forecast.")
        st.stop()

    target = forecast.iloc[-1]
    change = target.forecast - last_price

    st.markdown(f"#### {commodity} at {market}, {weeks} week{'s' if weeks > 1 else ''} out")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last recorded price", f"₦{last_price:,.0f}", help=f"Week of {last_date.date()}")
    c2.metric(
        f"Forecast for {target.date.date()}",
        f"₦{target.forecast:,.0f}",
        delta=f"{change:+,.0f} vs today",
    )
    c3.metric("Likely range", f"₦{target.lower:,.0f} – ₦{target.upper:,.0f}",
              help="90% of holdout errors at this horizon fell inside this band.")
    c4.metric("Typical error", f"±₦{model_mae:,.0f}/kg",
              help="Mean absolute error on the holdout window at this horizon.")

    # --- the signature comparison: this model against the trader's own rule ---
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown("**What this buys you over assuming the price holds steady**")

    comparison = pd.DataFrame({
        "Method": ["Assume price holds steady", "This model"],
        "Error per kg": [naive_mae, model_mae],
    })
    comparison["Cost on your consignment"] = comparison["Error per kg"] * quantity

    bars = (
        alt.Chart(comparison)
        .mark_bar(height=26, cornerRadiusEnd=3)
        .encode(
            x=alt.X("Cost on your consignment:Q",
                    title=f"Expected planning error on {quantity:,} kg (₦)",
                    axis=alt.Axis(format=",.0f")),
            y=alt.Y("Method:N", title=None, sort=None),
            color=alt.Color("Method:N", legend=None,
                            scale=alt.Scale(range=[CLAY, GREEN])),
            tooltip=[alt.Tooltip("Error per kg:Q", format=".2f"),
                     alt.Tooltip("Cost on your consignment:Q", format=",.0f")],
        )
        .properties(height=110)
    )
    st.altair_chart(bars, width="stretch")

    saving = (naive_mae - model_mae) * quantity
    st.markdown(
        f"At {weeks} week{'s' if weeks > 1 else ''} out, the model cuts expected error by "
        f"**{skill:.0f}%** — about **₦{saving:,.0f}** of planning error on a "
        f"{quantity:,} kg consignment."
    )

    # --- history and forward path -----------------------------------------
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    recent = series.tail(52)[["date", "price"]].rename(columns={"price": "value"})
    recent["kind"] = "Recorded"

    path = forecast[["date", "forecast"]].rename(columns={"forecast": "value"})
    path["kind"] = "Forecast"
    # Anchor the forecast line to the last recorded point so the two connect
    anchor = pd.DataFrame([{"date": last_date, "value": last_price, "kind": "Forecast"}])
    path = pd.concat([anchor, path], ignore_index=True)

    line = (
        alt.Chart(pd.concat([recent, path], ignore_index=True))
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("value:Q", title="₦ per kg", scale=alt.Scale(zero=False)),
            color=alt.Color("kind:N", title=None,
                            scale=alt.Scale(domain=["Recorded", "Forecast"],
                                            range=[INK, GREEN])),
            strokeDash=alt.StrokeDash("kind:N", legend=None,
                                      scale=alt.Scale(domain=["Recorded", "Forecast"],
                                                      range=[[1, 0], [5, 3]])),
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("value:Q", format=",.0f")],
        )
    )

    band = (
        alt.Chart(forecast)
        .mark_area(opacity=0.28, color=BAND)
        .encode(x="date:T", y=alt.Y("lower:Q", title=""), y2="upper:Q")
    )

    st.altair_chart(
        (band + line).properties(height=340, title="Last twelve months, and the path ahead"),
        width="stretch",
    )

    with st.expander("Week-by-week figures"):
        table = forecast[["date", "weeks_ahead", "forecast", "lower", "upper"]].copy()
        table["date"] = table["date"].dt.date
        table.columns = ["Week of", "Weeks ahead", "Forecast (₦)", "Low (₦)", "High (₦)"]
        st.dataframe(
            table.style.format({"Forecast (₦)": "{:,.0f}", "Low (₦)": "{:,.0f}",
                                "High (₦)": "{:,.0f}"}),
            width="stretch", hide_index=True,
        )


# ---------------------------------------------------------------------------
# Tab 2 — Track record
# ---------------------------------------------------------------------------
with tab_backtest:
    st.markdown(f"#### How it performed on {commodity} at {market}")
    st.markdown(
        '<p class="lede">Every point below was forecast by a model that had never seen '
        "it. The holdout window was withheld entirely during training, so this is a "
        "record of predictions, not of fitted values.</p>",
        unsafe_allow_html=True,
    )

    bt = backtest_series(history, bundle, market, commodity, weeks)

    if bt.empty:
        st.warning("No holdout observations available for this series.")
    else:
        bt_mae = float(np.abs(bt.actual - bt.predicted).mean())
        bt_naive = float(np.abs(bt.actual - bt.naive).mean())
        within = float(np.mean(np.abs(bt.actual - bt.predicted) <= bt_mae) * 100)

        m1, m2, m3 = st.columns(3)
        m1.metric("Error on this series", f"₦{bt_mae:,.1f}/kg")
        m2.metric("Naive rule, same weeks", f"₦{bt_naive:,.1f}/kg",
                  delta=f"{100 * (1 - bt_mae / bt_naive):+.0f}% better", delta_color="off")
        m3.metric("Weeks within typical error", f"{within:.0f}%")

        long = bt.melt(id_vars="date", value_vars=["actual", "predicted"],
                       var_name="kind", value_name="value")
        long["kind"] = long["kind"].map({"actual": "What happened",
                                         "predicted": "What was forecast"})

        chart = (
            alt.Chart(long)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("value:Q", title="₦ per kg", scale=alt.Scale(zero=False)),
                color=alt.Color("kind:N", title=None,
                                scale=alt.Scale(domain=["What happened", "What was forecast"],
                                                range=[INK, GREEN])),
                tooltip=[alt.Tooltip("date:T"), alt.Tooltip("value:Q", format=",.0f")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")

        residual = (
            alt.Chart(bt.assign(error=bt.predicted - bt.actual))
            .mark_bar(color=MUTED, opacity=0.75)
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("error:Q", title="Forecast minus actual (₦)"),
                tooltip=[alt.Tooltip("date:T"), alt.Tooltip("error:Q", format=",.1f")],
            )
            .properties(height=170, title="Where it ran high and where it ran low")
        )
        st.altair_chart(residual, width="stretch")


# ---------------------------------------------------------------------------
# Tab 3 — Model performance
# ---------------------------------------------------------------------------
with tab_performance:
    st.markdown("#### Accuracy across every forecast horizon")
    st.markdown(
        '<p class="lede">The naive rule — assuming the price holds at its last recorded '
        "value — is competitive one week out and falls apart as the horizon lengthens. "
        "That widening gap is where the model earns its keep.</p>",
        unsafe_allow_html=True,
    )

    rows = []
    for h, s in bundle["horizons"].items():
        rows.append({
            "Weeks ahead": h,
            "Model MAE (₦)": s["metrics"]["mae"],
            "Naive MAE (₦)": s["naive_metrics"]["mae"],
            "Model MAPE (%)": s["metrics"]["mape"],
            "Skill vs naive (%)": s["skill_vs_naive"],
        })
    perf = pd.DataFrame(rows)

    decay = perf.melt(id_vars="Weeks ahead",
                      value_vars=["Model MAE (₦)", "Naive MAE (₦)"],
                      var_name="Method", value_name="MAE")

    decay_chart = (
        alt.Chart(decay)
        .mark_line(point=True, strokeWidth=2.4)
        .encode(
            x=alt.X("Weeks ahead:Q", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("MAE:Q", title="Mean absolute error (₦/kg)"),
            color=alt.Color("Method:N", title=None,
                            scale=alt.Scale(domain=["Model MAE (₦)", "Naive MAE (₦)"],
                                            range=[GREEN, CLAY])),
            tooltip=["Weeks ahead", alt.Tooltip("MAE:Q", format=".2f"), "Method"],
        )
        .properties(height=340)
    )
    st.altair_chart(decay_chart, width="stretch")

    st.dataframe(
        perf.style.format({
            "Model MAE (₦)": "{:.2f}", "Naive MAE (₦)": "{:.2f}",
            "Model MAPE (%)": "{:.2f}", "Skill vs naive (%)": "{:.1f}",
        }),
        width="stretch", hide_index=True,
    )

    st.caption(
        f"All figures measured on the holdout window ({meta['test_window']}), which was "
        "withheld during training. The split is chronological: no training observation "
        "post-dates any test observation."
    )


# ---------------------------------------------------------------------------
# Tab 4 — About
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown("#### About this model")

    st.markdown(
        """
**What it does.** Forecasts retail prices for tomatoes, onions and peppers across four
Nigerian market centres, one to twelve weeks ahead, with a stated margin of error.

**How it works.** Each market–commodity pair is treated as its own price series. The model
reads recent price history (lags at 1, 2, 4 and 12 weeks), short and medium-term rolling
averages, momentum, and a cyclical encoding of the calendar month. A separate model is
trained for each forecast horizon, so a twelve-week forecast comes from an estimator that
only ever saw information available twelve weeks in advance.

**How it was tested.** On a strictly chronological holdout — the model is trained on the
past and scored on a future it never saw. Prediction intervals come from the empirical
distribution of holdout errors, so they widen naturally as the horizon lengthens rather
than resting on an assumption.
        """
    )

    st.warning(
        "**The prices in this model are synthetic.** They were generated to match the "
        "World Food Programme's Nigeria schema, not observed in the field. The accuracy "
        "figures describe how well the pipeline recovers a defined process — they are not "
        "evidence of real-world forecasting performance. Migrating to the live WFP extract "
        "is the first item on the roadmap.",
        icon="⚠️",
    )

    st.markdown("**What it cannot do**")
    st.markdown(
        """
- Forecast through shocks. A subsidy removal, border closure or currency move will break
  it, and it will not warn you first.
- Account for fuel prices, exchange rates, rainfall or conflict — none are inputs.
- Speak to farm-gate or wholesale prices, other commodities, other markets, or horizons
  beyond twelve weeks.
        """
    )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Coverage**")
        st.markdown(
            f"- Markets: {', '.join(meta['markets'])}\n"
            f"- Commodities: {', '.join(meta['commodities'])}\n"
            f"- Training window: {meta['train_window']}\n"
            f"- Holdout window: {meta['test_window']}"
        )
    with col_b:
        st.markdown("**Environment**")
        st.markdown("\n".join(f"- {k}: {v}" for k, v in meta["environment"].items()))

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.caption(
        "Built by Oluwatobi Ademosu for the 3MTT Data Science NextGen Capstone, Cohort 1. "
        "Full methodology, including a written account of a train/test split error found "
        "and corrected during development, is in the project notebooks."
    )
