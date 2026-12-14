import logging

from rich.console import Console
from rich.table import Table

from src.data_loader import load_demand_data
from src.decomposition import analyze_stationarity
from src.forecaster import train_and_forecast_by_product

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("demand_forecasting")
console = Console()

HORIZON_DAYS = 30


def print_stationarity(df):
    table = Table(title="Augmented Dickey-Fuller test per product", header_style="bold")
    table.add_column("Product")
    table.add_column("ADF statistic", justify="right")
    table.add_column("p-value", justify="right")
    table.add_column("Stationary (p < 0.05)", justify="center")
    for product, g in df.groupby("product_name"):
        r = analyze_stationarity(g.sort_values("ds"))
        table.add_row(
            product,
            f"{r['adf_statistic']:.3f}",
            f"{r['p_value']:.4f}",
            "yes" if r["is_stationary"] else "no",
        )
    console.print(table)


def print_metrics(metrics):
    table = Table(
        title=f"{HORIZON_DAYS}-day recursive forecast vs seasonal-naive baseline (test window)",
        header_style="bold",
    )
    table.add_column("Product")
    table.add_column("RMSE (units)", justify="right")
    table.add_column("MAPE model", justify="right")
    table.add_column("MAPE baseline", justify="right")
    table.add_column("95% interval coverage", justify="right")
    for product, m in metrics.items():
        table.add_row(
            product,
            f"{m['rmse']:.1f}",
            f"{m['mape_pct']:.1f}%",
            f"{m['baseline_mape_pct']:.1f}%",
            f"{m['interval_coverage_pct']:.0f}%",
        )
    console.print(table)


def print_forecast_sample(forecast_df):
    table = Table(title="First 3 forecast days per product", header_style="bold")
    for col in ["Date", "Product", "Actual", "Forecast", "Lower 95%", "Upper 95%"]:
        table.add_column(col, justify="right" if col not in ("Date", "Product") else "left")
    sample = forecast_df.groupby("product_name").head(3).sort_values(["product_name", "ds"])
    for _, r in sample.iterrows():
        table.add_row(
            r["ds"].strftime("%Y-%m-%d"),
            r["product_name"],
            f"{r['y']:,.1f}",
            f"{r['forecast_demand']:,.1f}",
            f"{r['lower_95']:,.1f}",
            f"{r['upper_95']:,.1f}",
        )
    console.print(table)


def main():
    df = load_demand_data()
    logger.info("Loaded %s rows for %s products", f"{len(df):,}", df["product_name"].nunique())
    print_stationarity(df)
    forecast_df, metrics = train_and_forecast_by_product(df, forecast_horizon_days=HORIZON_DAYS)
    print_metrics(metrics)
    print_forecast_sample(forecast_df)


if __name__ == "__main__":
    main()
