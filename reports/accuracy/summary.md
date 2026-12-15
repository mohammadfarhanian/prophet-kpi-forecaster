# Synthetic forecasting evaluation

All results use generated data, not customer observations. The original fixture was previously inspected; the challenge scenario is a separate characterization experiment, not real-world validation.

| Dataset | Method | n | MAE | RMSE | MASE | Coverage |
|---|---|---:|---:|---:|---:|---:|
| original | Prophet | 672 | 3.5822 | 4.4468 | 0.6030 | 91.07% |
| original | Last value | 672 | 13.0134 | 15.6426 | 2.1905 | — |
| original | Daily naive | 672 | 6.0576 | 7.4336 | 1.0206 | — |
| original | Weekly naive | 672 | 4.5755 | 5.6711 | 0.7704 | — |
| challenge | Prophet | 1931 | 6.3437 | 9.0928 | 0.7308 | 90.99% |
| challenge | Last value | 1931 | 10.6593 | 13.8777 | 1.3051 | — |
| challenge | Daily naive | 1931 | 8.8635 | 12.4579 | 1.0237 | — |
| challenge | Weekly naive | 1931 | 10.5553 | 14.8182 | 1.2571 | — |

## Interpretation

- Original: 21.71% relative MAE reduction against Weekly naive (negative means worse). 28/28 folds; 672/672 scheduled targets scored, 672 observed. Nominal interval coverage 95%; empirical 91.07%.
- Challenge: 28.43% relative MAE reduction against Daily naive (negative means worse). 84/84 folds; 1931/2016 scheduled targets scored, 1984 observed. Nominal interval coverage 95%; empirical 90.99%.

The common-target filter excludes missing actuals and targets unavailable to any baseline; this can underrepresent difficult missing-data periods. Intervals are not guarantees, especially under abrupt level shifts. MASE uses a 24-hour training-only scale. Raw-unit pooled metrics are appropriate here because all series share the same KPI units. No model tuning was performed against the challenge data.

See the CSV/JSON artifacts for per-series metrics, folds, predictions and exact settings.
