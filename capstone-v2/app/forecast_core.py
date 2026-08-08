"""
forecast_core.py
================
Shared forecasting logic for the Produce Price Forecasting project.

This module exists so that the notebook and the Streamlit app compute features
in EXACTLY the same way. Duplicating feature engineering between a notebook and
an app is one of the most common sources of silent training/serving skew: the
model performs well in the notebook and quietly worse in production because the
two pipelines drifted apart. One definition, imported by both, removes that risk.

Nothing in here imports Streamlit, so it can be unit-tested or reused headlessly.

Author: Oluwatobi Ademosu — 3MTT Data Science NextGen Cohort 1
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project-wide constants
# ---------------------------------------------------------------------------
KEY = ["market", "commodity"]     # one independent price series per pair
TARGET = "price"
SPLIT_DATE = pd.Timestamp("2023-07-01")   # train strictly before, test from here
MAX_HORIZON = 12                  # weeks ahead the app is allowed to forecast
FREQ = "W"                        # weekly observations (Sunday-stamped)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(data: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build calendar, lag and rolling features valid for a `horizon`-step forecast.

    Every historical feature is shifted by at least `horizon` within its own
    market-commodity series, so no value that would be unknown at forecast time
    can reach the model.

    Rows are NOT dropped here. The caller decides what to drop, because the
    forward-forecasting path deliberately keeps rows whose target is unknown.
    """
    d = data.sort_values(KEY + ["date"]).copy()
    grp = d.groupby(KEY, observed=True)[TARGET]

    # --- calendar structure -------------------------------------------------
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["week_of_year"] = d["date"].dt.isocalendar().week.astype(int)

    # Cyclical encoding, so December and January read as adjacent
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)

    # --- lagged prices ------------------------------------------------------
    for lag in [0, 1, 3, 11]:
        d[f"price_lag_{lag + horizon}"] = grp.shift(lag + horizon)

    # --- rolling statistics over already-shifted history --------------------
    shifted = grp.shift(horizon)
    by = [d[k] for k in KEY]
    d["rolling_mean_4"] = shifted.groupby(by).rolling(4).mean().reset_index(drop=True).values
    d["rolling_mean_12"] = shifted.groupby(by).rolling(12).mean().reset_index(drop=True).values
    d["rolling_std_4"] = shifted.groupby(by).rolling(4).std().reset_index(drop=True).values

    # --- momentum -----------------------------------------------------------
    d["price_momentum_1"] = d[f"price_lag_{horizon}"] - d[f"price_lag_{1 + horizon}"]

    return d.reset_index(drop=True)


def feature_columns(featured: pd.DataFrame) -> list[str]:
    """Return the model input columns, excluding identifiers and the target."""
    drop = {"date", "unit", "currency", TARGET, "market", "commodity"}
    return [c for c in featured.columns if c not in drop]


def encode(featured: pd.DataFrame, template_columns: list[str] | None = None,
           categories: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """One-hot encode market and commodity, optionally aligned to a template.

    `categories` matters more than it looks. When the app encodes a slice for a
    single market, `get_dummies` sees only one level, `drop_first=True` removes
    it, and every market flag silently becomes zero — so the model reads that
    row as the reference market and returns the wrong price. Declaring the full
    category set up front makes the encoding identical no matter how the frame
    is sliced. This is the exact class of training/serving skew this module
    exists to prevent, and it produces no error when it goes wrong.

    `template_columns` then forces the final column order to match training.
    """
    featured = featured.copy()

    if categories is not None:
        for col in KEY:
            featured[col] = pd.Categorical(featured[col], categories=categories[col])

    enc = pd.get_dummies(featured, columns=KEY, drop_first=True)
    keep = [c for c in enc.columns if c not in {"date", "unit", "currency", TARGET}]
    enc = enc[keep]

    if template_columns is not None:
        enc = enc.reindex(columns=template_columns, fill_value=0)

    return enc


# ---------------------------------------------------------------------------
# Forward forecasting
# ---------------------------------------------------------------------------
def extend_calendar(history: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Append `weeks` future dated rows per series, with an unknown target.

    This is the trick that makes forward forecasting work without recursion.
    Because every feature is shifted by the horizon, a row dated T+h draws its
    lags from prices at T and earlier — all of which are observed. So we can
    simply create the future row, run the same feature builder, and predict.

    Direct multi-horizon forecasting (one model per horizon) is used rather than
    feeding predictions back in as inputs, which compounds error at every step.
    """
    frames = [history]

    for (market, commodity), grp in history.groupby(KEY, observed=True):
        last_date = grp["date"].max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1), periods=weeks, freq=FREQ
        )
        frames.append(pd.DataFrame({
            "date": future_dates,
            "market": market,
            "commodity": commodity,
            "unit": grp["unit"].iloc[0],
            "currency": grp["currency"].iloc[0],
            TARGET: np.nan,
        }))

    return pd.concat(frames, ignore_index=True).sort_values(KEY + ["date"]).reset_index(drop=True)


def forecast_forward(history: pd.DataFrame, bundle: dict, market: str,
                     commodity: str, weeks: int) -> pd.DataFrame:
    """Forecast the next `weeks` observations for one market-commodity series.

    For each horizon h in 1..weeks we use the model trained specifically for
    that horizon, so the h-week-ahead forecast is made by an estimator that only
    ever saw information available h weeks in advance.

    Returns a frame with the date, point forecast and prediction interval.
    """
    extended = extend_calendar(history, weeks)
    last_observed = history.loc[
        (history.market == market) & (history.commodity == commodity), "date"
    ].max()

    rows = []
    for h in range(1, weeks + 1):
        spec = bundle["horizons"][h]
        target_date = last_observed + pd.Timedelta(weeks=h)

        featured = build_features(extended, horizon=h)
        row = featured[
            (featured.market == market)
            & (featured.commodity == commodity)
            & (featured.date == target_date)
        ]
        if row.empty:
            continue

        X = encode(row, template_columns=spec["feature_columns"],
                   categories=bundle["categories"])
        if X.isnull().to_numpy().any():
            continue   # not enough history to support this horizon

        point = float(spec["model"].predict(spec["scaler"].transform(X))[0])

        rows.append({
            "date": target_date,
            "weeks_ahead": h,
            "forecast": point,
            # Interval from the empirical distribution of holdout residuals at
            # this horizon — honest, and it widens naturally as h grows.
            "lower": point + spec["residual_q05"],
            "upper": point + spec["residual_q95"],
            "expected_error": spec["metrics"]["mae"],
        })

    return pd.DataFrame(rows)


def backtest_series(history: pd.DataFrame, bundle: dict, market: str,
                    commodity: str, horizon: int) -> pd.DataFrame:
    """Replay the holdout window for one series: what was predicted vs what happened.

    Uses the holdout-fitted model, not the production model, so this is a true
    out-of-sample view rather than a fitted-values plot.
    """
    spec = bundle["horizons"][horizon]

    featured = build_features(history, horizon=horizon).dropna()
    sel = featured[
        (featured.market == market)
        & (featured.commodity == commodity)
        & (featured.date >= SPLIT_DATE)
    ]
    if sel.empty:
        return pd.DataFrame()

    X = encode(sel, template_columns=spec["feature_columns"],
               categories=bundle["categories"])
    predicted = spec["holdout_model"].predict(spec["holdout_scaler"].transform(X))

    return pd.DataFrame({
        "date": sel["date"].values,
        "actual": sel[TARGET].values,
        "predicted": predicted,
        "naive": sel[f"price_lag_{horizon}"].values,
    })
