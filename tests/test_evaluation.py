import numpy as np
import pandas as pd
import pytest

from prophet_kpi_forecaster.config import ForecastConfig
from prophet_kpi_forecaster.evaluation import (
    BacktestConfig,
    fold_origins,
    mase_scale,
    run_backtest,
    seasonal_lags,
    seasonal_naive,
    summarize,
)


def data(values, frequency="h", name="a"):
    return pd.DataFrame(
        {
            "series_id": name,
            "timestamp": pd.date_range(
                "2026-01-01", periods=len(values), freq=frequency
            ),
            "value": values,
        }
    )


def config(**kwargs):
    return ForecastConfig(
        **{"minimum_history": 2, "horizon": 2, "uncertainty_samples": 0, **kwargs}
    )


def fake_predictor(history, settings):
    cfg = ForecastConfig.model_validate(settings)
    ts = cfg.timestamp_column
    future = pd.date_range(
        history[ts].max(), periods=cfg.horizon + 1, freq=cfg.frequency
    )[1:]
    point = np.full(len(future), history[cfg.value_column].iloc[-1])
    return pd.DataFrame(
        {
            ts: future,
            "forecast": point,
            "lower": point - 1 if cfg.uncertainty_samples else np.nan,
            "upper": point + 1 if cfg.uncertainty_samples else np.nan,
        }
    )


def test_original_fold_schedule():
    assert fold_origins(672, 24, BacktestConfig()) == list(range(335, 648, 24))
    assert fold_origins(10, 2, BacktestConfig(4, 2, 1)) == [3]
    assert fold_origins(5, 2, BacktestConfig(4, 2)) == []


@pytest.mark.parametrize(
    "freq,expected",
    [
        ("h", {"daily_naive": 24, "weekly_naive": 168}),
        ("30min", {"daily_naive": 48, "weekly_naive": 336}),
        ("D", {"daily_naive": 1, "weekly_naive": 7}),
        ("5h", {}),
        ("7D", {"weekly_naive": 1}),
    ],
)
def test_seasonal_lags(freq, expected):
    assert seasonal_lags(freq) == expected


@pytest.mark.parametrize("freq", ["MS", "W", "0h"])
def test_unsupported_eval_frequency(freq):
    with pytest.raises(ValueError, match="fixed-duration"):
        seasonal_lags(freq)


@pytest.mark.parametrize(
    "settings",
    [
        {"initial_history": 1},
        {"step": 0},
        {"max_folds": 0},
        {"mase_lag": 0},
        {"step": 1.5},
    ],
)
def test_invalid_options(settings):
    with pytest.raises(ValueError):
        BacktestConfig(**settings)


def test_seasonal_naive_long_horizon_and_missing():
    np.testing.assert_allclose(
        seasonal_naive(pd.Series([1.0, 2.0, 3.0]), 2, 5), [2, 3, 2, 3, 2]
    )
    np.testing.assert_allclose(
        seasonal_naive(pd.Series([1.0, np.nan]), 2, 3), [1, np.nan, 1]
    )
    assert np.isnan(seasonal_naive(pd.Series([1.0]), 2, 3)).all()


def test_mase_scale_training_only():
    assert mase_scale(pd.Series([1.0, 3.0, 5.0, np.nan, 9.0]), 1) == 2
    assert np.isnan(mase_scale(pd.Series([1.0, 1.0, 1.0]), 1))
    assert np.isnan(mase_scale(pd.Series([1.0, 2.0]), 2))


def test_future_values_cannot_change_training_or_predictions():
    raw = data([1.0, np.nan, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0], "5h")
    changed = raw.copy()
    changed.loc[4:, "value"] += 1000
    histories = []

    def capture(history, settings):
        histories.append(history.copy())
        return fake_predictor(history, settings)

    opts = BacktestConfig(4, 2, 1)
    first = run_backtest(raw, config(frequency="5h"), opts, predictor=capture)
    second = run_backtest(changed, config(frequency="5h"), opts, predictor=capture)
    pd.testing.assert_frame_equal(histories[0], histories[1])
    assert histories[0]["value"].tolist() == [1, 2, 3, 3]
    pd.testing.assert_series_equal(
        first.predictions["prediction"], second.predictions["prediction"]
    )
    pd.testing.assert_series_equal(
        first.predictions["mase_scale"], second.predictions["mase_scale"]
    )
    assert not first.predictions["actual"].equals(second.predictions["actual"])


def test_drop_trailing_gap_and_timestamp_alignment():
    raw = data([1.0, 2.0, np.nan, np.nan, 5.0, 6.0], "5h")

    def reverse(history, settings):
        assert len(history) == 2
        assert settings["horizon"] == 4
        return fake_predictor(history, settings).iloc[::-1]

    result = run_backtest(
        raw,
        config(frequency="5h", fill_method="drop"),
        BacktestConfig(4, 2, 1),
        predictor=reverse,
    )
    rows = result.predictions.query("method == 'prophet'")
    assert rows["timestamp"].tolist() == raw["timestamp"].iloc[-2:].tolist()
    assert rows["actual"].tolist() == [5, 6]
    assert rows["prediction"].tolist() == [2, 2]


def test_common_denominator_excludes_missing_targets_and_baselines():
    values = np.arange(180.0, dtype=float)
    # First origin 167, target 168..171: weekly lag 168 maps to 0..3.
    values[0] = np.nan
    values[169] = np.nan
    result = run_backtest(
        data(values),
        config(horizon=4),
        BacktestConfig(168, 4, 1),
        predictor=fake_predictor,
    )
    assert result.folds.iloc[0]["observed_targets"] == 3
    assert result.folds.iloc[0]["missing_baseline_targets"] == 1
    assert result.folds.iloc[0]["scored_targets"] == 2
    assert set(result.predictions.groupby("method")["scored"].sum()) == {2}
    summary = summarize(result, comparable_units=True)
    assert all(m["n"] == 2 for m in summary["per_series"])
    assert summary["common_scored_targets"] == 2


def test_missing_baseline_history_is_explicit():
    result = run_backtest(
        data(np.arange(12.0)),
        config(),
        BacktestConfig(8, 2, 1),
        predictor=fake_predictor,
    )
    assert result.folds.iloc[0]["status"] == "skipped"
    assert result.folds.iloc[0]["missing_baseline_targets"] == 2
    assert all(
        m["n"] == 0 and m["mae"] is None for m in summarize(result)["per_series"]
    )


def test_no_observed_targets_and_insufficient_series_reported():
    raw = pd.concat(
        [data([1.0, 2.0, 3.0, 4.0, np.nan, np.nan], "5h"), data([1.0, 2.0], "5h", "b")]
    )
    result = run_backtest(
        raw, config(frequency="5h"), BacktestConfig(4, 2, 1), predictor=fake_predictor
    )
    assert set(result.folds["reason"]) == {
        "no observed targets",
        "insufficient scheduled history or horizon",
    }
    assert result.predictions.empty
    assert summarize(result)["folds_scored"] == 0


def test_metrics_and_intervals():
    result = run_backtest(
        data([1.0, 2.0, 3.0, 4.0, 5.0, 7.0], "5h"),
        config(frequency="5h", uncertainty_samples=5),
        BacktestConfig(4, 2, 1),
        predictor=fake_predictor,
    )
    summary = summarize(result, comparable_units=True)
    m = summary["per_series"][0]
    assert m["mae"] == 2
    assert m["rmse"] == pytest.approx(np.sqrt(5))
    assert m["bias"] == -2
    assert m["mase"] == 2
    assert m["coverage"] == 0.5 and m["covered"] == 1
    assert m["interval_width"] == 2 and m["interval_n"] == 2
    assert summary["nominal_coverage"] == 0.95
    assert summary["aggregate"][0]["pooled"]["mae_improvement_pct"] == 0
    assert summarize(result)["aggregate"][0]["pooled"]["mae"] is None


def test_point_only_constant_history_mase_undefined():
    result = run_backtest(
        data([2.0] * 6, "5h"),
        config(frequency="5h"),
        BacktestConfig(4, 2, 1),
        predictor=fake_predictor,
    )
    m = summarize(result)["per_series"][0]
    assert m["mae"] == 0 and m["mase"] is None and m["mase_n"] == 0
    assert m["coverage"] is None and m["interval_n"] == 0
    assert m["mae_improvement_pct"] is None


def test_actual_duplicate_aggregation_and_off_grid_rejection():
    raw = data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "5h")
    extra = raw.iloc[[4]].copy()
    extra["value"] = 9.0
    combined = pd.concat([raw, extra])
    opts = BacktestConfig(4, 2, 1)
    result = run_backtest(
        combined, config(frequency="5h"), opts, predictor=fake_predictor
    )
    assert result.predictions.query("method == 'prophet'")["actual"].tolist() == [7, 6]
    extra["timestamp"] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="off-grid"):
        run_backtest(
            pd.concat([raw, extra]),
            config(frequency="5h"),
            opts,
            predictor=fake_predictor,
        )


def test_predictor_missing_timestamps_raises():
    def broken(history, settings):
        return fake_predictor(history, settings).iloc[:-1]

    with pytest.raises(ValueError, match="scheduled target timestamp"):
        run_backtest(
            data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "5h"),
            config(frequency="5h"),
            BacktestConfig(4, 2, 1),
            predictor=broken,
        )


def test_real_prophet_and_original_holdout():
    pytest.importorskip("prophet")
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cfg = ForecastConfig.from_json(root / "examples/config.json")
    raw = pd.read_csv(root / "examples/sample_kpis.csv")
    result = run_backtest(raw, cfg, BacktestConfig(648, 24, 1))
    summary = summarize(result, comparable_units=True)
    assert summary["folds_scored"] == 2
    assert summary["common_scored_targets"] == 48
    expected = {
        "last_value": 11.5422916666667,
        "daily_naive": 6.8470833333333,
        "weekly_naive": 5.0304166666667,
    }
    for metric in summary["aggregate"]:
        if metric["method"] in expected:
            assert metric["pooled"]["mae"] == pytest.approx(
                expected[metric["method"]], abs=1e-8
            )
    prophet = summary["aggregate"][0]["pooled"]
    assert prophet["interval_n"] == 48
    assert 0 <= prophet["coverage"] <= 1


def test_history_quality_skip_and_unequal_series_weights():
    first = data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], "5h")
    second = data([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "5h", "b")
    raw = pd.concat([first, second])
    result = run_backtest(
        raw, config(frequency="5h"), BacktestConfig(4, 2), predictor=fake_predictor
    )
    m = summarize(result, comparable_units=True)["aggregate"][0]
    assert m["pooled"]["n"] == 6
    assert m["pooled"]["mae"] == 6
    assert m["equal_series"]["mae"] == 8.25
    result = run_backtest(
        raw,
        config(frequency="5h", minimum_observed_history=5),
        BacktestConfig(4, 2),
        predictor=fake_predictor,
    )
    assert result.folds["status"].tolist() == ["skipped", "scored", "skipped"]


def test_actual_prophet_future_mutation_regression():
    pytest.importorskip("prophet")
    x = np.arange(60.0, dtype=float)
    values = 100 + 5 * np.sin(x / 4)
    values[38:40] = np.nan
    raw = data(values, "5h")
    changed = raw.copy()
    changed.loc[40:, "value"] += 1000
    cfg = config(frequency="5h", horizon=4)
    opts = BacktestConfig(40, 4, 1)
    first = run_backtest(raw, cfg, opts).predictions
    second = run_backtest(changed, cfg, opts).predictions
    np.testing.assert_allclose(
        first["prediction"], second["prediction"], rtol=1e-6, atol=1e-6
    )
