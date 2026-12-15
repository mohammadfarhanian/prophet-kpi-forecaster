# Prophet KPI Forecaster

[![Quality checks](https://github.com/mohammadfarhanian/prophet-kpi-forecaster/actions/workflows/quality.yml/badge.svg)](https://github.com/mohammadfarhanian/prophet-kpi-forecaster/actions/workflows/quality.yml)

Reproducible, CPU-based forecasting of multiple independent KPI time series with Prophet, chronological backtesting, seasonal baselines and configurable uncertainty intervals.

## Problem and approach

Operational metrics such as request counts often exhibit daily and weekly patterns. The package accepts a table of historical KPI measurements, groups observations by configurable identifiers and produces a forecast for each eligible series. Prophet provides an interpretable additive trend and seasonality model; the original weekly Fourier order and prior scale are preserved. Daily and yearly seasonality retain Prophet's automatic behavior. There is no hierarchical reconciliation or shared model across series.

```mermaid
flowchart LR
    A[CSV / Parquet] --> B[Normalize and validate]
    B --> C[Group independent KPI series]
    C --> D[Regularize and check history]
    D --> E[Prophet per series]
    E --> F[Point forecasts and intervals]
    F --> G[CSV / Parquet output]
    C --> H[Chronological split per origin]
    H --> I[Prepare training only]
    I --> J[Prophet and naive baselines]
    J --> K[Common observed targets]
    K --> L[Metrics and evidence]
```

## Results on synthetic data

Two predefined expanding-window experiments use 24-hour forecasts and daily origin steps. The first uses the original 28-day fixture (two series); the second uses four 42-day series representing seasonality, trend, a level shift and noisy gaps. Initial history is 14 and 21 days respectively. All figures below are from actual local executions, not customer data or an independent real-world test.

| Dataset | Method | MAE | RMSE | MASE |
|---|---|---:|---:|---:|
| Original | **Prophet** | **3.5822** | **4.4468** | **0.6030** |
| Original | Weekly naive | 4.5755 | 5.6711 | 0.7704 |
| Original | Daily naive | 6.0576 | 7.4336 | 1.0206 |
| Original | Last value | 13.0134 | 15.6426 | 2.1905 |
| Challenge | **Prophet** | **6.3437** | **9.0928** | **0.7308** |
| Challenge | Daily naive | 8.8635 | 12.4579 | 1.0237 |
| Challenge | Weekly naive | 10.5553 | 14.8182 | 1.2571 |
| Challenge | Last value | 10.6593 | 13.8777 | 1.3051 |

Prophet reduced pooled MAE by **21.71%** on the original fixture and **28.43%** on the challenge dataset relative to the strongest evaluated aggregate baseline in each experiment. All 112 series-origin folds completed; each method was scored on the same 672 original and 1,931 challenge targets.

![Measured rolling-origin MAE by method](reports/accuracy/model_comparison.png)

![Observed history and a predefined 24-hour Prophet forecast](reports/accuracy/forecast_original.png)

Nominal 95% prediction intervals covered 91.07% of original targets and 90.99% of challenge targets. The level-shift series had only 81.94% coverage. This is a material limitation, not a guarantee of calibrated uncertainty. See [coverage by scenario](reports/accuracy/interval_coverage.png) and the [level-shift forecast](reports/accuracy/forecast_challenge.png).

Full [accuracy summary](reports/accuracy/summary.md), [original metrics](reports/accuracy/original/metrics.json), [challenge metrics](reports/accuracy/challenge/metrics.json), prediction records, fold diagnostics and [provenance](reports/accuracy/provenance.json) are in `reports/accuracy/`.

## Quick start

Python 3.12 and uv are the reference environment. The declared Python range is 3.10–3.12; local acceptance and CI target 3.12.

```bash
git clone https://github.com/mohammadfarhanian/prophet-kpi-forecaster.git
cd prophet-kpi-forecaster
uv sync --locked --extra dev --extra parquet
uv run --no-sync prophet-kpi-forecast examples/sample_kpis.csv output/forecast.csv --config examples/config.json
```

Input example (CSV; `.parquet` and `.pq` are also supported with the parquet extra):

```csv
region,metric,timestamp,value
north,request_count,2026-01-01 00:00:00,110.0
north,request_count,2026-01-01 01:00:00,115.0
```

These two rows only illustrate the schema; use the full sample for forecasting. The example configuration produces 24 future hourly rows per eligible series, with columns `region, metric, timestamp, lower, forecast, upper`. Set `uncertainty_samples` to zero for point-only output; interval fields remain missing rather than fabricated.

## Configuration and data preparation

Start with [examples/config.json](examples/config.json); copy it before changing settings.

| Setting | Meaning |
|---|---|
| `timestamp_column`, `value_column`, `series_columns` | Input schema and independent series identifiers |
| `frequency`, `horizon` | Sampling interval and forecast steps |
| `minimum_history` | Minimum usable rows after preparation |
| `minimum_observed_history`, `minimum_coverage` | Optional genuine-observation thresholds (defaults: 2 and 0.0) |
| `fill_method` | `interpolate`, `forward`, `zero` or `drop` |
| `weekly_seasonality` | Enabled, Fourier order and prior scale |
| `interval_width`, `uncertainty_samples` | Nominal interval level and sampling count |
| `lower_bound`, `upper_bound` | Optional forecast and interval clipping |
| `workers` | One for sequential; zero selects available CPUs, bounded by group count |
| `random_seed` | Optional deterministic sampling and fitting seed |

Timestamps are normalized to UTC and represented without timezone information. Invalid timestamps are dropped with diagnostics; nonfinite values are treated as missing. Duplicate measurements at one timestamp are averaged. Off-grid observations, duplicate column names and missing/blank identifiers are rejected. The regular grid is prepared independently for each series, with observed, imputed and prepared counts and coverage logged. Interpolation and the forward-fill policy can use backward filling at the leading edge, within the available history only. Insufficient series are skipped with diagnostics; a model-fitting failure is fail-fast and identifies the failing group index.

## Backtesting and evaluation

```bash
uv run --no-sync python scripts/run_backtest.py examples/sample_kpis.csv output/backtest \
  --config examples/config.json --initial-history 336 --step 24 --seed 42 --comparable-units
```

For each origin, split raw observations chronologically before regularization and imputation. Train on the prefix only and score genuine future observations. Seasonal naive repeats the last daily or weekly pattern using frequency-aware lags; last-value uses the latest observed measurement. Missing actuals or unavailable baseline values are excluded from the common comparison set. The evaluator handles the forecast-origin gap when dropping trailing missing history.

Metrics include MAE, RMSE, signed bias (prediction minus actual), MASE with a training-only seasonal scale, empirical interval coverage and mean interval width. Pooled and equal-weight series summaries are available; raw-unit pooled errors require explicit `--comparable-units` and should not mix unlike KPI units. These experiments use a 24-hour MASE scale. A zero or unavailable scale is reported as undefined rather than replaced with a misleading value. See `folds.csv`, `predictions.csv` and `metrics.json` in the output directory.

## Parallel performance

Spawn-based process workers avoid inheriting multithreaded numerical state via fork. The measured median wall-clock runtime includes startup, data preparation, fitting, prediction and CSV output. Three measured repetitions and one warmup per configuration were run on an Intel Core Ultra 7 155H (22 logical CPUs), with one thread per numerical library.

| Series | 1 worker | 2 workers | 4 workers |
|---:|---:|---:|---:|
| 2 | 1.140 s | 1.929 s | — |
| 24 | 3.274 s | 3.108 s | 2.657 s |

Two workers were slower on the small workload; four workers achieved a 1.23× speedup on 24 series. Worker count should be selected for the workload, not assumed to improve performance. All measured runs produced the expected forecasts with seeded numerical consistency. [Timings and provenance](reports/performance/) and [runtime figure](reports/performance/parallel_runtime.png) provide the details.

## Tests and reproducibility

```bash
uv lock --check
uv run --no-sync ruff check src tests examples scripts
uv run --no-sync ruff format --check src tests examples scripts
uv run --no-sync python -m pytest -q
uv run --no-sync python -m scripts.verify_evidence
```

The local locked-environment acceptance included 107 passing tests, covering real Prophet fits, data handling, leakage checks, baseline metrics, seeded process workers, CSV/Parquet, CLI and evidence generation. GitHub Actions runs quality and smoke checks; the workflow status badge reports its actual status.

To regenerate the experiments, use a clean checkout and new output directories:

```bash
uv run --no-sync python scripts/build_evidence.py output/reproduced_accuracy
uv run --no-sync python scripts/benchmark_parallel.py output/reproduced_performance --repeats 3
```

The archived evidence was produced at source commit `fe68ddeb1c75601d3a8ba3d6ba986aed593da52e`. The lockfile, source revision, seeds, dataset checksums and runtime environment are recorded in the provenance files; the archive has its own checksum manifest. The seeded accuracy artifacts were reproduced byte-for-byte in the reference environment. Exact reproducibility across OSes or dependency versions is not guaranteed, and runtime measurements naturally vary. The offline verifier checks archived hashes, common denominators, pooled metrics and performance summaries without refitting.

## Limitations

- Synthetic results demonstrate behavior on defined scenarios only, not real customer accuracy, production availability or scale. The original fixture was previously inspected; the challenge scenario is characterization, not independent real-world validation.
- Common-target filtering can exclude difficult missing-data periods. Imputation and duplicate averaging are configurable or documented assumptions, not universally appropriate KPI policies.
- The evaluator supports fixed-duration frequencies; the forecasting CLI also accepts positive calendar offsets. Abrupt regime changes can reduce accuracy and interval coverage. Clipping can alter coverage and interval width.
- Seeded fitting temporarily controls NumPy global RNG state; use sequential calls or isolated process workers rather than concurrent threads in one process. For spawn-based library use, guard entry points with `if __name__ == "__main__":`; use one worker in interactive contexts.
- The locked dependency versions emit upstream Prophet/NumPy timedelta deprecation warnings. Future compatibility requires retesting. No peak-memory, distributed-scale or production-load benchmark has been performed.
