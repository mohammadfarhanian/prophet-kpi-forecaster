"""Chronological evaluation for independent, fixed-frequency KPI series."""

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Tick

from .config import ForecastConfig
from .data import normalize_observations, prepare_data


@dataclass(frozen=True)
class BacktestConfig:
    initial_history: int = 336
    step: int = 24
    max_folds: int | None = None
    mase_lag: int | None = None

    def __post_init__(self):
        for name in ("initial_history", "step", "max_folds", "mase_lag"):
            value = getattr(self, name)
            if value is None and name in {"max_folds", "mase_lag"}:
                continue
            if type(value) is not int or value < (
                2 if name == "initial_history" else 1
            ):
                raise ValueError(f"Invalid backtest {name}: {value!r}")


def seasonal_lags(frequency: str) -> dict[str, int]:
    offset = to_offset(frequency)
    if not isinstance(offset, Tick) or offset.nanos <= 0:
        raise ValueError("Backtesting requires a positive fixed-duration frequency")
    lags = {}
    for name, days in (("daily_naive", 1), ("weekly_naive", 7)):
        period = days * 86_400 * 1_000_000_000  # nanoseconds in fixed UTC days
        if period % offset.nanos == 0:
            lags[name] = period // offset.nanos
    return lags


def fold_origins(length: int, horizon: int, options: BacktestConfig) -> list[int]:
    """Zero-based origin indices; each fold has a full scheduled horizon."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    origins = list(range(options.initial_history - 1, length - horizon, options.step))
    return origins[: options.max_folds]


def seasonal_naive(history: pd.Series, lag: int, horizon: int) -> np.ndarray:
    """Repeat the last scheduled historical season, preserving missing values."""
    if lag < 1 or horizon < 1:
        raise ValueError("lag and horizon must be positive")
    if len(history) < lag:
        return np.full(horizon, np.nan)
    pattern = history.iloc[-lag:].to_numpy(dtype=float)
    return np.resize(pattern, horizon)


def mase_scale(history: pd.Series, lag: int) -> float:
    """Training-only MAE of the lagged naive forecast on observed pairs."""
    if lag < 1:
        raise ValueError("MASE lag must be positive")
    differences = (history - history.shift(lag)).abs().dropna()
    scale = float(differences.mean()) if len(differences) else np.nan
    return scale if np.isfinite(scale) and scale > 0 else np.nan


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    folds: pd.DataFrame
    methods: tuple[str, ...]
    mase_lag: int
    nominal_coverage: float | None


PREDICTION_COLUMNS = [
    "series",
    "origin",
    "timestamp",
    "lead",
    "method",
    "actual",
    "prediction",
    "lower",
    "upper",
    "mase_scale",
    "scored",
]
FOLD_COLUMNS = [
    "series",
    "origin",
    "status",
    "reason",
    "scheduled",
    "observed_targets",
    "scored_targets",
    "missing_baseline_targets",
    "prepared_rows",
]


def run_backtest(
    frame: pd.DataFrame,
    config: ForecastConfig,
    options: BacktestConfig = BacktestConfig(),
    *,
    predictor: Callable | None = None,
) -> BacktestResult:
    """Split on a per-series clock before imputation; evaluate observed labels only.

    ``predictor`` has the same signature as forecast_series and allows focused tests.
    Model failures are not swallowed. History-ineligible folds are reported.
    """
    lags = seasonal_lags(config.frequency)
    scale_lag = options.mase_lag or lags.get("daily_naive", 1)
    methods = ("prophet", "last_value", *lags)
    if predictor is None:
        from .model import forecast_series

        predictor = forecast_series
    # Normalization/duplicate aggregation is local to each timestamp. No fitting,
    # interpolation, forward/backward filling, or resampling occurs here.
    data = normalize_observations(frame, config)
    ts, value = config.timestamp_column, config.value_column
    keys = config.series_columns
    grouper = keys[0] if len(keys) == 1 else keys
    offset = to_offset(config.frequency)
    horizon = config.horizon
    records, folds = [], []
    for _, series in data.groupby(grouper, sort=False, dropna=False):
        metadata = {k: series.iloc[0][k] for k in keys}
        label = json.dumps(
            {
                k: v.item() if isinstance(v, np.generic) else v
                for k, v in metadata.items()
            },
            sort_keys=True,
            default=str,
            ensure_ascii=False,
        )
        raw = series.set_index(ts)[value].sort_index().astype(float)
        grid = pd.date_range(raw.index.min(), raw.index.max(), freq=offset)
        if len(raw.index.difference(grid)):
            raise ValueError(f"Series {label} contains off-grid timestamps")
        origins = fold_origins(len(grid), horizon, options)
        if not origins:
            folds.append(
                {
                    "series": label,
                    "origin": pd.NaT,
                    "status": "skipped",
                    "reason": "insufficient scheduled history or horizon",
                    "scheduled": 0,
                    "observed_targets": 0,
                    "scored_targets": 0,
                    "missing_baseline_targets": 0,
                    "prepared_rows": 0,
                }
            )
        for index in origins:
            origin = grid[index]
            target_grid = grid[index + 1 : index + 1 + horizon]
            # Reindex the training partition only, including known elapsed gaps.
            historical = raw.loc[:origin].reindex(grid[: index + 1])
            actual = raw.reindex(target_grid).to_numpy(dtype=float)
            observed = np.isfinite(actual)
            fold = {
                "series": label,
                "origin": origin,
                "status": "skipped",
                "reason": "",
                "scheduled": horizon,
                "observed_targets": int(observed.sum()),
                "scored_targets": 0,
                "missing_baseline_targets": 0,
                "prepared_rows": 0,
            }
            if not observed.any():
                fold["reason"] = "no observed targets"
                folds.append(fold)
                continue
            training = historical.rename(value).rename_axis(ts).reset_index()
            for k, v in metadata.items():
                training[k] = v
            try:
                prepared = prepare_data(training, config)
            except ValueError as exc:
                if str(exc) != "No series contains enough usable history to forecast":
                    raise
                fold["reason"] = str(exc)
                folds.append(fold)
                continue
            fold["prepared_rows"] = len(prepared)
            # With fill_method=drop, the model's last training timestamp may
            # precede the evaluation origin. Predict across that elapsed gap.
            last = prepared[ts].max()
            gap = int((origin - last) // pd.Timedelta(offset.nanos, unit="ns"))
            model_config = config.model_copy(update={"horizon": horizon + gap})
            forecast = predictor(prepared, model_config.model_dump())
            if forecast[ts].duplicated().any():
                raise ValueError("Predictor returned duplicate timestamps")
            indexed = forecast.set_index(ts)
            if not target_grid.isin(indexed.index).all():
                raise ValueError(
                    "Predictor did not return every scheduled target timestamp"
                )
            aligned = indexed.reindex(target_grid)
            point = aligned["forecast"].to_numpy(dtype=float)
            lower = aligned["lower"].to_numpy(dtype=float)
            upper = aligned["upper"].to_numpy(dtype=float)
            if not np.isfinite(point).all():
                raise ValueError("Predictor returned non-finite point forecasts")
            if config.uncertainty_samples:
                if not (
                    np.isfinite(lower).all()
                    and np.isfinite(upper).all()
                    and (lower <= upper).all()
                ):
                    raise ValueError("Predictor returned invalid uncertainty intervals")
            elif not (np.isnan(lower).all() and np.isnan(upper).all()):
                raise ValueError("Disabled uncertainty must produce missing intervals")
            last_observed = historical.dropna().iloc[-1]
            estimates = {
                "prophet": point,
                "last_value": np.full(horizon, last_observed),
            }
            estimates.update(
                {
                    name: seasonal_naive(historical, lag, horizon)
                    for name, lag in lags.items()
                }
            )
            # Apply the same operational output bounds to all point methods.
            for name in methods[1:]:
                if config.lower_bound is not None:
                    estimates[name] = np.maximum(estimates[name], config.lower_bound)
                if config.upper_bound is not None:
                    estimates[name] = np.minimum(estimates[name], config.upper_bound)
            baseline_available = np.logical_and.reduce(
                [np.isfinite(estimates[name]) for name in methods[1:]]
            )
            scored = observed & baseline_available
            fold["missing_baseline_targets"] = int(
                (observed & ~baseline_available).sum()
            )
            fold["scored_targets"] = int(scored.sum())
            fold["status"] = "scored" if scored.any() else "skipped"
            if not scored.any():
                fold["reason"] = "no common observed targets with available baselines"
            folds.append(fold)
            scale = mase_scale(historical, scale_lag)
            for name, estimates_for_method in estimates.items():
                for j, timestamp in enumerate(target_grid):
                    records.append(
                        {
                            "series": label,
                            "origin": origin,
                            "timestamp": timestamp,
                            "lead": j + 1,
                            "method": name,
                            "actual": actual[j],
                            "prediction": estimates_for_method[j],
                            "lower": lower[j] if name == "prophet" else np.nan,
                            "upper": upper[j] if name == "prophet" else np.nan,
                            "mase_scale": scale,
                            "scored": bool(scored[j]),
                        }
                    )
    return BacktestResult(
        pd.DataFrame(records, columns=PREDICTION_COLUMNS),
        pd.DataFrame(folds, columns=FOLD_COLUMNS),
        methods,
        scale_lag,
        config.interval_width if config.uncertainty_samples else None,
    )


def _metrics(rows: pd.DataFrame) -> dict:
    error = rows["prediction"] - rows["actual"]
    n = len(rows)
    scaled = (
        (error.abs() / rows["mase_scale"]).replace([np.inf, -np.inf], np.nan).dropna()
    )
    intervals = rows.dropna(subset=["lower", "upper"])
    inside = (intervals["actual"] >= intervals["lower"]) & (
        intervals["actual"] <= intervals["upper"]
    )
    return {
        "n": n,
        "mae": float(error.abs().mean()) if n else None,
        "rmse": float(np.sqrt((error**2).mean())) if n else None,
        "bias": float(error.mean()) if n else None,
        "mase": float(scaled.mean()) if len(scaled) else None,
        "mase_n": len(scaled),
        "interval_n": len(intervals),
        "covered": int(inside.sum()),
        "coverage": float(inside.mean()) if len(intervals) else None,
        "interval_width": float((intervals["upper"] - intervals["lower"]).mean())
        if len(intervals)
        else None,
    }


def summarize(result: BacktestResult, *, comparable_units: bool = False) -> dict:
    """Score all methods on shared support; pool raw units only when requested."""
    rows = result.predictions.loc[result.predictions["scored"].astype(bool)]
    per_series = []
    # Include ineligible series in the summary, even if they have no predictions.
    for series in result.folds["series"].unique():
        for method in result.methods:
            metrics = _metrics(
                rows.loc[(rows["series"] == series) & (rows["method"] == method)]
            )
            per_series.append(dict(series=series, method=method, **metrics))
    reference = next(
        (
            name
            for name in ("weekly_naive", "daily_naive", "last_value")
            if name in result.methods
        ),
        None,
    )

    def improvement(mae, baseline):
        return (
            None
            if mae is None or baseline is None or baseline == 0
            else 100 * (baseline - mae) / baseline
        )

    lookup = {(m["series"], m["method"]): m["mae"] for m in per_series}
    for m in per_series:
        m["mae_improvement_pct"] = improvement(
            m["mae"], lookup.get((m["series"], reference))
        )
    aggregate = []
    for method in result.methods:
        pooled = _metrics(rows.loc[rows["method"] == method])
        series_metrics = [m for m in per_series if m["method"] == method and m["n"]]
        fields = ("mae", "rmse", "bias", "mase", "coverage", "interval_width")
        macro = {}
        for field in fields:
            values = [m[field] for m in series_metrics if m[field] is not None]
            macro[field] = float(np.mean(values)) if values else None
        if not comparable_units:
            for field in ("mae", "rmse", "bias", "interval_width"):
                pooled[field] = macro[field] = None
        aggregate.append(
            {
                "method": method,
                "series_scored": len(series_metrics),
                "pooled": pooled,
                "equal_series": macro,
            }
        )
    baseline = next((m for m in aggregate if m["method"] == reference), None)
    for m in aggregate:
        for scope in ("pooled", "equal_series"):
            m[scope]["mae_improvement_pct"] = improvement(
                m[scope]["mae"], baseline[scope]["mae"] if baseline else None
            )
    return {
        "reference_method": reference,
        "mase_lag": result.mase_lag,
        "nominal_coverage": result.nominal_coverage,
        "comparable_units": comparable_units,
        "folds_total": len(result.folds),
        "folds_scored": int((result.folds["status"] == "scored").sum()),
        "scheduled_targets": int(result.folds["scheduled"].sum()),
        "observed_targets": int(result.folds["observed_targets"].sum()),
        "common_scored_targets": int(result.folds["scored_targets"].sum()),
        "per_series": per_series,
        "aggregate": aggregate,
    }
