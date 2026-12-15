# Prophet KPI Forecaster

This repository contains the Prophet part of a larger KPI forecasting pipeline. It was separated from the original application so the forecasting logic can be reviewed and run without internal services or project-specific configuration.

The pipeline reads grouped time-series data, regularizes each series, fills gaps, fits one Prophet model per series, and writes point forecasts with uncertainty intervals. Independent series can be processed in parallel.

## What is included

- CSV and Parquet input
- Configurable series identifiers, frequency, and forecast horizon
- Duplicate timestamp aggregation and missing-value handling
- Custom weekly seasonality
- Parallel forecasting across independent series
- Optional lower and upper output bounds
- A command-line interface and reproducible sample-data generator

## Project layout

```text
src/prophet_kpi_forecaster/
  cli.py       command-line entry point
  config.py    validated JSON configuration
  data.py      input validation and time-series preparation
  model.py     Prophet model construction and prediction
  pipeline.py  orchestration, parallel execution, and output
examples/
  config.json
  generate_sample_data.py
```

## Installation

Use Python 3.10, 3.11, or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For Parquet input or output:

```bash
pip install -e ".[parquet]"
```

## Run the example

```bash
python examples/generate_sample_data.py
prophet-kpi-forecast \
  examples/sample_kpis.csv \
  output/forecast.csv \
  --config examples/config.json
```

The output contains the series columns followed by:

| column | meaning |
| --- | --- |
| `timestamp` | forecast timestamp |
| `lower` | lower uncertainty bound |
| `forecast` | Prophet point forecast |
| `upper` | upper uncertainty bound |

## Input format

The input must be in long format. Each row represents one observation.

```csv
region,metric,timestamp,value
north,request_count,2026-01-01 00:00:00,118.4
north,request_count,2026-01-01 01:00:00,123.1
south,request_count,2026-01-01 00:00:00,91.7
```

`series_columns` in the configuration defines which columns identify an independent time series. In the example, each `(region, metric)` pair is modeled separately.

## Configuration

```json
{
  "timestamp_column": "timestamp",
  "value_column": "value",
  "series_columns": ["region", "metric"],
  "frequency": "1h",
  "horizon": 24,
  "interval_width": 0.95,
  "uncertainty_samples": 500,
  "minimum_history": 168,
  "workers": 2,
  "lower_bound": 0,
  "upper_bound": null,
  "fill_method": "interpolate",
  "weekly_seasonality": {
    "enabled": true,
    "fourier_order": 3,
    "prior_scale": 0.01
  }
}
```

When `uncertainty_samples` is `0`, point forecasts are returned with missing
`lower` and `upper` values (empty CSV fields or null Parquet values). No
uncertainty interval is calculated in this mode.

Each series must lie on its configured timestamp grid, anchored at its first
normalized timestamp. Off-grid observations are rejected instead of silently
removed; upstream aggregation must use an explicit KPI-appropriate policy.

`minimum_history` counts usable rows **after** preparation, as in the original
pipeline. `minimum_observed_history` (default `2`) counts distinct timestamps
with a finite numeric value after duplicate aggregation, before imputation.
`minimum_coverage` (default `0.0`) is the minimum ratio of these observed
timestamps to the full regular grid between the first and last input timestamp.
For example, set it to `0.8` to require at least 80% observed coverage.
Rejected series are logged; if none remain, the pipeline fails. The preparation
log reports observed, grid, prepared and imputed counts and coverage. Duplicate
observations at the same timestamp continue to be aggregated using their mean;
this is not necessarily the right policy for every KPI.

Naive timestamps are interpreted as UTC. Timezone-aware timestamps are converted
to UTC, then timezone information is removed for Prophet. Prefer unambiguous ISO
8601 inputs; local daylight-saving calendars require explicit upstream handling.
Invalid timestamps are dropped with a warning and non-finite numeric values are
treated as missing. Empty datasets, duplicate input column names, missing or blank
series identifiers, unknown configuration fields and forecast-output name
conflicts are rejected.

`workers: 0` uses the available CPU count. Set it to `1` when debugging.

The supported fill methods are:

- `interpolate`: time interpolation followed by edge filling
- `forward`: forward fill followed by backward fill
- `zero`: replace missing values with zero
- `drop`: keep only observed timestamps

## Notes

Prophet uncertainty intervals describe model uncertainty under Prophet's assumptions; they are not guaranteed coverage. For production use, interval quality should be checked through rolling backtests on representative series.

Before publishing code extracted from a workplace project, confirm that the repository contains no confidential data and that you have permission to share the implementation.

## Historical evaluation

Use an expanding-window rolling-origin backtest instead of a random split:

```bash
python scripts/run_backtest.py examples/sample_kpis.csv output/backtest \
    --config examples/config.json --initial-history 336 --step 24 \
    --comparable-units
```

The initial history and step are counts of scheduled timestamps at the configured
frequency; the forecast horizon comes from the existing forecast configuration.
The original hourly example yields 14 daily origins per series. Use `--max-folds`
for a reduced smoke test. The evaluator is sequential across folds and currently
supports positive fixed-duration frequencies (not calendar offsets such as
month starts); the forecasting CLI retains its existing frequency support.

Timestamp normalization and duplicate aggregation are local to each observation
time. Training is split before filling gaps, including elapsed gaps through the
origin. No evaluation labels are imputed. Forecasts are aligned to the scheduled
target timestamps, including when `drop` leaves the model history ending before
the origin. Insufficient histories are reported in `folds.csv`; invalid input and
unexpected model errors fail the run. Baselines use the last observed value and,
where the frequency divides the seasonal duration exactly, the preceding daily
and weekly patterns. Long horizons repeat the historical pattern. Missing
seasonal history is not fabricated; all methods are scored on the same common
observed targets, with exclusions visible in the fold and prediction files.
All methods respect the configured output bounds.

`predictions.csv` includes scheduled targets, observed actuals, predictions and a
common-scoring flag. `metrics.json` contains MAE, RMSE, signed bias (prediction
minus actual), MASE, relative MAE improvement, and interval coverage/width.
MASE uses only finite training pairs at the daily lag where supported (otherwise
lag 1), or `--mase-lag`; a zero or unavailable denominator yields missing MASE.
Coverage measures the fraction of scored targets inside Prophet's returned
interval, not a guarantee of future coverage. Disabled uncertainty produces no
interval metrics. Pooled metrics weight forecast-target pairs; equal-series
metrics average series metrics. For overlapping horizons, a target predicted at
multiple origins counts once per forecast. Raw-unit aggregate errors and interval
width are suppressed unless `--comparable-units` is explicitly supplied. The
example uses the same KPI units for both series. These synthetic evaluations do
not establish performance on real operational data. Interval sampling is stochastic by default. Set `random_seed` in the forecast
configuration, or pass `--seed 42` to `scripts/run_backtest.py` for seeded
experiments. Stable per-series/per-training-endpoint seeds are derived with
SHA-256, passed to Stan fitting and used to temporarily seed NumPy during
fitting and uncertainty prediction. The previous NumPy RNG state is restored.
The seeded path is intended for sequential calls or separate process workers,
not concurrent threads in one process. Exact repeatability must be verified
within the selected environment; it is not guaranteed across versions or OSes.

A separate fixed synthetic characterization scenario can be generated with
`python scripts/generate_challenge_data.py output/challenge.csv`. It uses seed
20261215, four 42-day hourly series (seasonal, trend, level shift, noisy gaps),
with a level shift after day 28 and missing observations in the noisy series.
The predefined evaluation uses 21 days of initial history, 24-hour horizons,
24-hour steps and forecast seed 42. Do not tune against this scenario and then
claim it is an independent test. Common-target exclusions are explicitly
reported; results do not measure performance on missing ground truth.

## Locked development environment and batch execution

Python 3.12 is the reference interpreter. The package retains its declared
Python 3.10–3.12 range; the reference environment and CI exercise Python 3.12.
Install the committed lockfile with `uv sync --locked --extra dev --extra parquet`.
Run `uv run --no-sync python -m pytest` and `uv run --no-sync ruff check src tests examples scripts`.

Parallel workers use the explicit `spawn` start method to avoid inheriting
multithreaded parent state through `fork`. Spawn has startup overhead; use one
worker for interactive notebooks or small workloads where appropriate. Call the
parallel pipeline under an `if __name__ == "__main__":` guard in Python scripts.
Model or worker failures fail the batch with group-index context and preserve the
underlying exception chain; no partial forecast is written after a model failure.
Insufficient history is handled by the existing preparation diagnostics. CI runs
real Prophet and Parquet integration checks plus a reduced backtest, not the full
published benchmark. Upstream Prophet/NumPy deprecation warnings are retained
for visibility rather than globally suppressed.
