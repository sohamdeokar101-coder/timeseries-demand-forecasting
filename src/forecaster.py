"""Per-product demand forecasting with honest evaluation.

The 30-day forecast is recursive: each day's prediction is fed back in as
the lag for the next day, so the model never sees actual values from the
forecast window. Prediction intervals come from errors on a separate
validation window, not from the test set, and their real coverage on the
test window is reported.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

FEATURE_COLS = [
    "day_of_week",
    "month",
    "day_of_year",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_std_7",
]
Z_95 = 1.96


def _calendar_features(ds: pd.Timestamp) -> dict[str, int]:
    return {"day_of_week": ds.day_of_week, "month": ds.month, "day_of_year": ds.day_of_year}


def _lag_features(history: list[float]) -> dict[str, float]:
    last7 = np.asarray(history[-7:], dtype=float)
    return {
        "lag_1": history[-1],
        "lag_7": history[-7],
        "rolling_mean_7": float(last7.mean()),
        "rolling_std_7": float(last7.std(ddof=1)),
    }


def create_product_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds lag, rolling and calendar features per product (training rows only use past values)."""
    frames = []
    for _, group in df.groupby("product_name"):
        g = group.sort_values("ds").copy()
        g["day_of_week"] = g["ds"].dt.day_of_week
        g["month"] = g["ds"].dt.month
        g["day_of_year"] = g["ds"].dt.day_of_year
        g["lag_1"] = g["y"].shift(1)
        g["lag_7"] = g["y"].shift(7)
        g["rolling_mean_7"] = g["y"].shift(1).rolling(window=7).mean()
        g["rolling_std_7"] = g["y"].shift(1).rolling(window=7).std()
        frames.append(g)
    return pd.concat(frames, ignore_index=True).dropna().reset_index(drop=True)


def recursive_forecast(
    model: RandomForestRegressor, history: list[float], dates: pd.Series
) -> np.ndarray:
    """Forecasts each date in turn, feeding predictions back in as lags."""
    hist = list(history)
    preds = []
    for ds in dates:
        row = {**_calendar_features(pd.Timestamp(ds)), **_lag_features(hist)}
        pred = float(model.predict(pd.DataFrame([row])[FEATURE_COLS])[0])
        preds.append(pred)
        hist.append(pred)
    return np.asarray(preds)


def seasonal_naive(history: list[float], horizon: int) -> np.ndarray:
    """Baseline: repeat the last observed week."""
    last_week = np.asarray(history[-7:], dtype=float)
    return np.resize(last_week, horizon)


def _fit(train: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(train[FEATURE_COLS], train["y"])
    return model


def train_and_forecast_by_product(
    df: pd.DataFrame, forecast_horizon_days: int = 30
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trains one model per product and evaluates a recursive forecast on the last `forecast_horizon_days`.

    Split per product (oldest to newest): train | validation (horizon days) | test (horizon days).
    1. Fit on train, forecast the validation window recursively, and use those errors to size the interval.
    2. Refit on train + validation, forecast the test window recursively, and score it against
       a seasonal-naive baseline.
    """
    h = forecast_horizon_days
    featured = create_product_lag_features(df)
    results, metrics = [], {}

    for product, p in featured.groupby("product_name"):
        p = p.sort_values("ds").reset_index(drop=True)
        if len(p) < 3 * h:
            raise ValueError(
                f"{product}: need at least {3 * h} rows after feature creation, got {len(p)}"
            )
        train, val, test = p.iloc[: -2 * h], p.iloc[-2 * h : -h], p.iloc[-h:]

        # 1. Interval width from validation errors (never touches the test window)
        val_model = _fit(train)
        val_pred = recursive_forecast(val_model, train["y"].tolist(), val["ds"])
        val_resid_sd = float(np.std(val["y"].to_numpy() - val_pred, ddof=1))
        half_width = Z_95 * val_resid_sd

        # 2. Final model and test forecast
        model = _fit(pd.concat([train, val]))
        history = pd.concat([train, val])["y"].tolist()
        pred = recursive_forecast(model, history, test["ds"])
        base = seasonal_naive(history, h)
        y_true = test["y"].to_numpy()

        lower = np.clip(pred - half_width, 0, None)
        upper = pred + half_width
        mape = mean_absolute_percentage_error(y_true, pred) * 100
        base_mape = mean_absolute_percentage_error(y_true, base) * 100

        res = test[["ds", "product_name", "y"]].copy()
        res["forecast_demand"] = pred.round(2)
        res["baseline_demand"] = base.round(2)
        res["lower_95"] = lower.round(2)
        res["upper_95"] = upper.round(2)
        results.append(res)

        metrics[product] = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, pred))), 2),
            "mape_pct": round(float(mape), 2),
            "baseline_mape_pct": round(float(base_mape), 2),
            "interval_coverage_pct": round(
                float(np.mean((y_true >= lower) & (y_true <= upper)) * 100), 1
            ),
        }

    return pd.concat(results, ignore_index=True), metrics
