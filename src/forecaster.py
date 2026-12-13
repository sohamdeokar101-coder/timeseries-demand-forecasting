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


def create_product_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineers calendar and lag features per product (vectorised with groupby)."""
    g = df.sort_values(["product_name", "ds"]).copy()
    g["day_of_week"] = g["ds"].dt.dayofweek
    g["month"] = g["ds"].dt.month
    g["day_of_year"] = g["ds"].dt.dayofyear

    by_product = g.groupby("product_name")["y"]
    g["lag_1"] = by_product.shift(1)
    g["lag_7"] = by_product.shift(7)
    shifted = by_product.shift(1)
    g["rolling_mean_7"] = shifted.groupby(g["product_name"]).transform(
        lambda s: s.rolling(window=7).mean()
    )
    g["rolling_std_7"] = shifted.groupby(g["product_name"]).transform(
        lambda s: s.rolling(window=7).std()
    )
    return g.dropna().reset_index(drop=True)


def train_and_forecast_by_product(
    df: pd.DataFrame, forecast_horizon_days: int = 30
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trains forecasting models for each named product and projects 30-day demand."""
    featured_df = create_product_lag_features(df)
    feature_cols = FEATURE_COLS

    forecast_results = []
    metrics_summary = {}

    for product, p_data in featured_df.groupby("product_name"):
        train_size = len(p_data) - forecast_horizon_days
        train_df = p_data.iloc[:train_size]
        test_df = p_data.iloc[train_size:]

        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(train_df[feature_cols], train_df["y"])

        preds = rf.predict(test_df[feature_cols])
        y_true = test_df["y"].values

        rmse = np.sqrt(mean_squared_error(y_true, preds))
        mape = mean_absolute_percentage_error(y_true, preds) * 100

        res = test_df[["ds", "product_name"]].copy()
        res["forecast_demand"] = np.round(preds, 2)
        # Approximate 95% prediction interval, assuming normally distributed errors
        # with the backtest RMSE (demand cannot be negative, so clip at 0).
        margin = 1.96 * rmse
        res["lower_ci_95"] = np.round(np.clip(preds - margin, 0, None), 2)
        res["upper_ci_95"] = np.round(preds + margin, 2)

        forecast_results.append(res)
        metrics_summary[product] = {
            "rmse": round(float(rmse), 2),
            "mape_pct": round(float(mape), 2),
        }

    final_forecast_df = pd.concat(forecast_results, ignore_index=True)
    return final_forecast_df, metrics_summary
