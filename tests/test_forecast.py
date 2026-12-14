import numpy as np
import pytest

from src.data_loader import GERMAN_PRODUCTS, generate_german_retail_data
from src.decomposition import analyze_stationarity
from src.forecaster import (
    create_product_lag_features,
    seasonal_naive,
    train_and_forecast_by_product,
)


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    return generate_german_retail_data(n_days=200, out_dir=tmp_path_factory.mktemp("data"))


def test_stationarity_returns_statistics(df):
    one = df[df["product_name"] == df["product_name"].iloc[0]]
    result = analyze_stationarity(one)
    assert {"adf_statistic", "p_value", "is_stationary"} <= result.keys()


def test_lag_features_only_use_past_values(df):
    feats = create_product_lag_features(df)
    g = feats[feats["product_name"] == feats["product_name"].iloc[0]].reset_index(drop=True)
    # lag_1 on each row equals the previous row's actual value
    assert np.allclose(g["lag_1"].iloc[1:].to_numpy(), g["y"].iloc[:-1].to_numpy())


def test_lag_features_do_not_leak_across_products(tmp_path):
    small = generate_german_retail_data(n_days=30, out_dir=tmp_path)
    featured = create_product_lag_features(small)
    # lag_7 and the shifted 7-day rolling window drop the first 7 rows of each product.
    assert len(featured) == len(GERMAN_PRODUCTS) * (30 - 7)
    assert featured[["lag_1", "lag_7", "rolling_mean_7"]].notna().all().all()


def test_forecast_shape_and_columns(df):
    horizon = 14
    forecast_df, metrics = train_and_forecast_by_product(df, forecast_horizon_days=horizon)
    n_products = df["product_name"].nunique()
    assert len(forecast_df) == horizon * n_products
    assert {"forecast_demand", "baseline_demand", "lower_95", "upper_95"} <= set(
        forecast_df.columns
    )
    assert (forecast_df["lower_95"] <= forecast_df["forecast_demand"]).all()
    assert (forecast_df["forecast_demand"] <= forecast_df["upper_95"]).all()
    for m in metrics.values():
        assert m["mape_pct"] >= 0
        assert 0 <= m["interval_coverage_pct"] <= 100


def test_too_little_data_raises(df):
    short = df.groupby("product_name").head(40)
    with pytest.raises(ValueError):
        train_and_forecast_by_product(short, forecast_horizon_days=30)


def test_seasonal_naive_repeats_last_week():
    history = list(range(1, 15))
    assert seasonal_naive(history, 10).tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9, 10]
