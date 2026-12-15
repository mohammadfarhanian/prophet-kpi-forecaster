import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prophet_kpi_forecaster.config import ForecastConfig

ROOT = Path(__file__).resolve().parents[1]


def test_worker_count_is_bounded(monkeypatch):
    pytest.importorskip("prophet")
    from prophet_kpi_forecaster import pipeline

    monkeypatch.setattr(pipeline.os, "cpu_count", lambda: 8)
    assert pipeline._worker_count(0, 3) == 3
    assert pipeline._worker_count(2, 10) == 2
    assert pipeline._worker_count(1, 1) == 1
    monkeypatch.setattr(pipeline.os, "cpu_count", lambda: None)
    assert pipeline._worker_count(0, 10) == 1


def test_sequential_failure_keeps_existing_output(monkeypatch, tmp_path):
    pytest.importorskip("prophet")
    from prophet_kpi_forecaster import pipeline

    cfg = ForecastConfig.from_json(ROOT / "examples/config.json").model_copy(
        update={"workers": 1}
    )
    out = tmp_path / "forecast.csv"
    out.write_text("previous complete output\n", encoding="utf-8")

    def fail(group, settings):
        raise ValueError("synthetic model failure")

    monkeypatch.setattr(pipeline, "forecast_series", fail)
    with pytest.raises(RuntimeError, match="series index 0") as exc:
        pipeline.run_forecast(ROOT / "examples/sample_kpis.csv", out, cfg)
    assert isinstance(exc.value.__cause__, ValueError)
    assert out.read_text(encoding="utf-8") == "previous complete output\n"


def test_spawn_pool_failure_reports_group():
    pytest.importorskip("prophet")
    from prophet_kpi_forecaster import pipeline

    cfg = ForecastConfig(
        minimum_history=2, horizon=2, random_seed=42, uncertainty_samples=0
    )
    good = pd.DataFrame(
        {
            "series_id": "a",
            "timestamp": pd.date_range("2026-01-01", periods=48, freq="h"),
            "value": np.arange(48, dtype=float),
        }
    )
    bad = good.assign(series_id="b").drop(columns="value")
    with pytest.raises(
        RuntimeError, match="Parallel forecast failed for series index 1"
    ):
        pipeline._forecast_in_parallel([good, bad], cfg, 2)


def test_spawn_context_and_stable_result_order(monkeypatch):
    pytest.importorskip("prophet")
    from concurrent.futures import Future

    from prophet_kpi_forecaster import pipeline

    calls = []

    class FakePool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 2
            assert mp_context.get_start_method() == "spawn"
            assert mp_context.get_start_method() in mp.get_all_start_methods()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, func, group, settings, index):
            calls.append(index)
            result = Future()
            result.set_result(group)
            return result

    monkeypatch.setattr(pipeline, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(
        pipeline, "as_completed", lambda futures: reversed(list(futures))
    )
    groups = [pd.DataFrame({"value": [1]}), pd.DataFrame({"value": [2]})]
    result = pipeline._forecast_in_parallel(groups, ForecastConfig(), 2)
    assert calls == [0, 1]
    for actual, expected in zip(result, groups, strict=True):
        pd.testing.assert_frame_equal(actual, expected)


def test_cli_module_parallel_and_parquet_roundtrip(tmp_path):
    pytest.importorskip("prophet")
    pytest.importorskip("pyarrow")
    raw = pd.read_csv(ROOT / "examples/sample_kpis.csv")
    raw = raw.sample(frac=1, random_state=17)
    input_path = tmp_path / "input.parquet"
    raw.to_parquet(input_path, index=False)
    output_path = tmp_path / "forecast.parquet"
    cfg = ForecastConfig.from_json(ROOT / "examples/config.json").model_copy(
        update={
            "workers": 2,
            "random_seed": 42,
            "horizon": 3,
            "uncertainty_samples": 20,
        }
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(cfg.model_dump_json(), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "prophet_kpi_forecaster",
            str(input_path),
            str(output_path),
            "--config",
            str(config_path),
        ],
        check=True,
        timeout=120,
    )
    forecast = pd.read_parquet(output_path)
    assert forecast.columns.tolist() == [
        "region",
        "metric",
        "timestamp",
        "lower",
        "forecast",
        "upper",
    ]
    assert len(forecast) == 6
    assert forecast.groupby(["region", "metric"]).size().tolist() == [3, 3]
    assert np.isfinite(forecast[["lower", "forecast", "upper"]].to_numpy()).all()
    assert (forecast["lower"] <= forecast["upper"]).all()
    pd.testing.assert_frame_equal(
        forecast,
        forecast.sort_values(["region", "metric", "timestamp"]).reset_index(drop=True),
    )


def test_backtest_cli_writes_consistent_evidence(tmp_path):
    pytest.importorskip("prophet")
    out = tmp_path / "backtest"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_backtest.py"),
            str(ROOT / "examples/sample_kpis.csv"),
            str(out),
            "--config",
            str(ROOT / "examples/config.json"),
            "--max-folds",
            "1",
            "--seed",
            "42",
            "--comparable-units",
        ],
        check=True,
        timeout=120,
    )
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    folds = pd.read_csv(out / "folds.csv")
    predictions = pd.read_csv(out / "predictions.csv")
    assert metrics["folds_scored"] == len(folds) == 2
    assert metrics["common_scored_targets"] == 48
    assert len(predictions) == 192
    assert predictions.groupby("method")["scored"].sum().eq(48).all()
    assert metrics["configuration"]["random_seed"] == 42
    assert {row["pooled"]["n"] for row in metrics["aggregate"]} == {48}
