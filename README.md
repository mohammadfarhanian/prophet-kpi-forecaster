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
