# Time-series demand forecasting

[![CI](https://github.com/sohamdeokar101-coder/timeseries-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/sohamdeokar101-coder/timeseries-demand-forecasting/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A per-product daily demand forecasting pipeline. It checks stationarity with the Augmented Dickey-Fuller test, builds lag and calendar features, trains one Random Forest per product, and produces a **30-day recursive forecast with 95% prediction intervals**. Every model is compared against a seasonal-naive baseline.

> **Data note.** The data is **synthetic**. `src/data_loader.py` generates it as trend + weekly pattern + yearly seasonality + Gaussian noise (sd = 20 units) for four example products. It shows how the pipeline works end to end. The error numbers below describe this simulated series, not real retail demand.

## How the evaluation works

For each product the last 60 days are held out, oldest to newest:

| Window | Length | Used for |
| --- | --- | --- |
| Train | all earlier days | fitting the model |
| Validation | 30 days | sizing the 95% interval from recursive forecast errors |
| Test | 30 days | final scores, after refitting on train + validation |

- **Recursive forecast.** Each day's prediction becomes the lag for the next day, so no actual values from the forecast window leak into the features.
- **Intervals from validation, not test.** Interval width = 1.96 × the standard deviation of validation errors. The real coverage on the test window is reported, so you can see whether the interval holds.
- **Baseline.** Seasonal-naive repeats the last observed week. A model only adds value if it beats this.

## Results (synthetic data, `python main.py`)

| Product | RMSE (units) | MAPE model | MAPE seasonal-naive | 95% interval coverage |
| --- | ---: | ---: | ---: | ---: |
| Adidas Ultraboost 5 Sneakers | 24.0 | 2.2% | 2.3% | 87% |
| Bosch Series 6 Espresso Machine | 28.3 | 6.8% | 9.2% | 90% |
| Puma German Football Jersey | 27.4 | 6.3% | 7.8% | 100% |
| Siemens iQ500 Washing Machine | 23.5 | 2.5% | 2.7% | 97% |

**Reading the results.** The Random Forest beats the baseline clearly on two products and only marginally on the other two. The RMSE of about 24 units is close to the noise level built into the data (sd = 20), so most of the remaining error can't be predicted. Coverage of 87 to 100% over 30 days is roughly consistent with a 95% interval. The two products under 95% suggest the interval is slightly too narrow when the trend keeps rising, which trees can't extrapolate.

None of the four series is stationary by the ADF test (p > 0.05), as expected with a built-in upward trend.

## Project structure

```
src/data_loader.py     synthetic data generator and CSV loader
src/decomposition.py   ADF test and seasonal decomposition
src/forecaster.py      features, recursive forecast, baseline, intervals, metrics
main.py                runs the pipeline and prints the tables above
tests/                 pytest suite (runs with ruff lint in GitHub Actions)
```

## Run it

```bash
git clone https://github.com/sohamdeokar101-coder/timeseries-demand-forecasting.git
cd timeseries-demand-forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m pytest -q
```

## Next steps

- Replace the synthetic series with real demand data, for example German electricity load from [SMARD](https://www.smard.de/en/downloadcenter/download-market-data).
- Add a detrending step or a gradient boosting model with a trend feature, so forecasts can extrapolate a rising trend.
- Use rolling-origin backtesting over several windows instead of a single test window.

## Development

```bash
pip install ruff pytest
ruff check .      # lint
ruff format .     # auto-format
pytest            # tests
```

## License

Released under the [MIT License](LICENSE).
