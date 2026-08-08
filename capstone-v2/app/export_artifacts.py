"""
export_artifacts.py
===================
Run this ONCE, from the repository root, after the notebook is final:

    python app/export_artifacts.py

It trains one model per forecast horizon (1 to 12 weeks), measures each one on
the same chronological holdout the notebook uses, and writes a single bundle the
Streamlit app loads at startup:

    models/app_bundle.joblib

Why a separate export step rather than training inside the app:

1. Streamlit re-runs the whole script on every widget interaction. Training in
   the app would retrain twelve models every time someone moved a slider.
2. The deployed app should serve exactly the artefacts that were reviewed, not
   whatever a fresh training run happens to produce.
3. It keeps the app file about presentation and the model file about modelling.

Each horizon stores TWO fitted models:

  * holdout_model  — fitted on the training window only. Used for the backtest
                     tab and for the published metrics, so those numbers are
                     genuinely out of sample.
  * model          — refitted on the complete history. Used for live forecasts,
                     because in production you want every observation you have.

Author: Oluwatobi Ademosu — 3MTT Data Science NextGen Cohort 1
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_core import (  # noqa: E402
    KEY, MAX_HORIZON, SPLIT_DATE, TARGET, build_features, encode,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wfp_food_prices_nga_simulated.csv"
OUT_PATH = ROOT / "models" / "app_bundle.joblib"


def score(y_true, y_pred) -> dict:
    """Standard metric set, plus MAPE which travels across price levels."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    print(f"Reading history from {DATA_PATH.relative_to(ROOT)}")
    history = pd.read_csv(DATA_PATH, parse_dates=["date"])
    history = history.sort_values(KEY + ["date"]).reset_index(drop=True)
    print(f"  {len(history):,} rows, "
          f"{history.groupby(KEY, observed=True).ngroups} series, "
          f"{history.date.min().date()} to {history.date.max().date()}")

    # The full category set, declared once and reused everywhere. Without this,
    # encoding a single-market slice in the app produces a different column space
    # from training — silently, and with no error.
    categories = {
        "market": sorted(history.market.unique().tolist()),
        "commodity": sorted(history.commodity.unique().tolist()),
    }

    bundle = {"horizons": {}, "history": history, "categories": categories}

    print(f"\nTraining one model per horizon (1 to {MAX_HORIZON} weeks)")
    print(f"{'h':>3}  {'MAE':>8}  {'MAPE':>7}  {'naive MAE':>10}  {'skill':>7}")
    print("-" * 44)

    for h in range(1, MAX_HORIZON + 1):
        featured = build_features(history, horizon=h).dropna().reset_index(drop=True)

        train = featured[featured.date < SPLIT_DATE]
        test = featured[featured.date >= SPLIT_DATE]

        # Assertions, same discipline as the notebook: a split that silently
        # stops being chronological is the failure mode this project exists to avoid.
        assert train.date.max() < test.date.min(), f"h={h}: split leaks"
        assert len(train) and len(test), f"h={h}: empty partition"

        X_train_raw = encode(train, categories=categories)
        feature_cols = list(X_train_raw.columns)
        X_test_raw = encode(test, template_columns=feature_cols, categories=categories)

        # --- holdout fit: produces the honest, published metrics -------------
        holdout_scaler = StandardScaler().fit(X_train_raw)
        holdout_model = Ridge().fit(holdout_scaler.transform(X_train_raw), train[TARGET])

        test_pred = holdout_model.predict(holdout_scaler.transform(X_test_raw))
        metrics = score(test[TARGET].values, test_pred)

        # The naive rule at this horizon, for the skill score
        naive_pred = test[f"price_lag_{h}"].values
        naive_metrics = score(test[TARGET].values, naive_pred)
        skill = 100 * (1 - metrics["mae"] / naive_metrics["mae"])

        # Empirical residual quantiles give an honest prediction interval that
        # widens naturally with horizon, rather than a nominal band we assume.
        residuals = test[TARGET].values - test_pred

        # --- production fit: everything we have, for live forecasting --------
        X_all_raw = encode(featured, template_columns=feature_cols, categories=categories)
        prod_scaler = StandardScaler().fit(X_all_raw)
        prod_model = Ridge().fit(prod_scaler.transform(X_all_raw), featured[TARGET])

        bundle["horizons"][h] = {
            "model": prod_model,
            "scaler": prod_scaler,
            "holdout_model": holdout_model,
            "holdout_scaler": holdout_scaler,
            "feature_columns": feature_cols,
            "metrics": metrics,
            "naive_metrics": naive_metrics,
            "skill_vs_naive": float(skill),
            "residual_q05": float(np.percentile(residuals, 5)),
            "residual_q95": float(np.percentile(residuals, 95)),
        }

        print(f"{h:>3}  {metrics['mae']:>8.2f}  {metrics['mape']:>6.2f}%  "
              f"{naive_metrics['mae']:>10.2f}  {skill:>6.1f}%")

    # --- metadata the About tab reads --------------------------------------
    bundle["meta"] = {
        "split_date": str(SPLIT_DATE.date()),
        "train_window": f"{history.date.min().date()} to {SPLIT_DATE.date()}",
        "test_window": f"{SPLIT_DATE.date()} to {history.date.max().date()}",
        "markets": sorted(history.market.unique().tolist()),
        "commodities": sorted(history.commodity.unique().tolist()),
        "is_synthetic_data": True,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUT_PATH, compress=3)

    size_mb = OUT_PATH.stat().st_size / 1e6
    print(f"\nBundle written to {OUT_PATH.relative_to(ROOT)} ({size_mb:.2f} MB)")
    print(json.dumps(bundle["meta"]["environment"], indent=2))


if __name__ == "__main__":
    main()
