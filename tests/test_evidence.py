import numpy as np
import pandas as pd
import pytest

from scripts.benchmark_parallel import make_input, summarize, validate_forecast


def test_performance_input_is_deterministic():
    first = make_input(2)
    pd.testing.assert_frame_equal(first, make_input(2))
    assert len(first) == 1344
    assert first.groupby("region").size().tolist() == [672, 672]


def test_performance_summary_uses_medians_and_per_workload_reference():
    rows = pd.DataFrame(
        {
            "series_count": [2] * 4 + [24] * 4,
            "workers": [1, 1, 2, 2] * 2,
            "seconds": [2, 4, 4, 6, 8, 12, 3, 5],
        }
    )
    result = summarize(rows)
    np.testing.assert_allclose(result["median_seconds"], [3, 5, 10, 4])
    np.testing.assert_allclose(result["speedup"], [1, 0.6, 1, 2.5])


def test_forecast_validation_rejects_changed_predictions():
    frame = pd.DataFrame(
        {
            "region": "series_000",
            "metric": "request_count",
            "timestamp": pd.date_range("2026-01-29", periods=24, freq="h").astype(str),
            "lower": 1.0,
            "forecast": 2.0,
            "upper": 3.0,
        }
    )
    validate_forecast(frame, 1, frame.copy())
    changed = frame.copy()
    changed.loc[0, "forecast"] = 2.1
    with pytest.raises(AssertionError):
        validate_forecast(changed, 1, frame)
    with pytest.raises(ValueError, match="row count"):
        validate_forecast(frame.iloc[:-1], 1)


def test_evidence_validation_and_forecast_plot(tmp_path):
    import json

    from scripts.build_evidence import METHODS, plot_forecast, read_evaluation

    origin = pd.Timestamp("2026-01-01 01:00")
    timestamp = pd.Timestamp("2026-01-01 02:00")
    series = json.dumps({"region": "north", "metric": "request_count"})
    rows = []
    aggregates = []
    for method in METHODS:
        model = method == "prophet"
        rows.append(
            {
                "series": series,
                "origin": origin,
                "timestamp": timestamp,
                "method": method,
                "actual": 10.0,
                "prediction": 11.0,
                "lower": 9.0 if model else np.nan,
                "upper": 12.0 if model else np.nan,
                "mase_scale": 2.0,
                "scored": True,
            }
        )
        aggregates.append(
            {
                "method": method,
                "pooled": {
                    "n": 1,
                    "mae": 1.0,
                    "rmse": 1.0,
                    "bias": 1.0,
                    "mase": 0.5,
                    "mase_n": 1,
                    "covered": int(model),
                    "interval_n": int(model),
                    "coverage": 1.0 if model else None,
                    "interval_width": 3.0 if model else None,
                },
            }
        )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(tmp_path / "predictions.csv", index=False)
    pd.DataFrame(
        {
            "status": ["scored"],
            "scheduled": [1],
            "observed_targets": [1],
            "scored_targets": [1],
        }
    ).to_csv(tmp_path / "folds.csv", index=False)
    metrics = {
        "scheduled_targets": 1,
        "observed_targets": 1,
        "common_scored_targets": 1,
        "folds_scored": 1,
        "folds_total": 1,
        "aggregate": aggregates,
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    _, loaded = read_evaluation(tmp_path)
    raw = pd.DataFrame(
        {
            "region": "north",
            "timestamp": pd.date_range("2026-01-01", periods=2, freq="h"),
            "value": [8.0, 9.0],
        }
    )
    plot_forecast(raw, loaded, "north", origin, tmp_path / "test.png")
    assert (tmp_path / "test.png").stat().st_size > 1000
    predictions.loc[predictions["method"] == "daily_naive", "scored"] = False
    predictions.to_csv(tmp_path / "predictions.csv", index=False)
    with pytest.raises(AssertionError):
        read_evaluation(tmp_path)
