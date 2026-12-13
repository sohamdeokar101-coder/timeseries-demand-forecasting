from src.data_loader import GERMAN_PRODUCTS, generate_german_retail_data
from src.decomposition import analyze_stationarity
from src.forecaster import create_product_lag_features, train_and_forecast_by_product


def test_stationarity_report_keys():
    df = generate_german_retail_data(n_days=100)
    stationarity = analyze_stationarity(df)
    assert "adf_statistic" in stationarity
    assert "p_value" in stationarity


def test_lag_features_do_not_leak_across_products():
    df = generate_german_retail_data(n_days=30)
    featured = create_product_lag_features(df)
    # 7-day rolling window on a shifted series drops the first 7 rows of each product.
    assert len(featured) == len(GERMAN_PRODUCTS) * (30 - 7)
    assert featured[["lag_1", "lag_7", "rolling_mean_7"]].notna().all().all()


def test_forecasting_pipeline():
    df = generate_german_retail_data(n_days=100)
    horizon = 7
    forecast_df, metrics = train_and_forecast_by_product(df, forecast_horizon_days=horizon)

    assert len(forecast_df) == horizon * len(GERMAN_PRODUCTS)
    assert {"forecast_demand", "lower_ci_95", "upper_ci_95"} <= set(forecast_df.columns)
    assert (forecast_df["lower_ci_95"] <= forecast_df["forecast_demand"]).all()
    assert (forecast_df["forecast_demand"] <= forecast_df["upper_ci_95"]).all()
    assert set(metrics) == set(GERMAN_PRODUCTS)
    assert all(m["mape_pct"] >= 0.0 for m in metrics.values())
