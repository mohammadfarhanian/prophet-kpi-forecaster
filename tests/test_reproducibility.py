import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from prophet_kpi_forecaster.config import ForecastConfig
from prophet_kpi_forecaster.data import prepare_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5])
def test_invalid_random_seed(seed):
    with pytest.raises(ValidationError):
        ForecastConfig(random_seed=seed)


def test_seed_is_optional():
    assert ForecastConfig().random_seed is None
    assert ForecastConfig(random_seed=0).random_seed == 0


def test_rng_restored_on_success_and_failure():
    pytest.importorskip("prophet")
    from prophet_kpi_forecaster.model import _numpy_seed

    original = np.random.get_state()
    try:
        np.random.seed(123)
        expected = np.random.random(5)
        np.random.seed(123)
        with _numpy_seed(987):
            np.random.random(100)
        np.testing.assert_array_equal(np.random.random(5), expected)
        np.random.seed(123)
        with pytest.raises(RuntimeError, match="test failure"), _numpy_seed(987):
            np.random.random(100)
            raise RuntimeError("test failure")
        np.testing.assert_array_equal(np.random.random(5), expected)
    finally:
        np.random.set_state(original)


def test_seed_derivation_is_stable_and_separates_series_and_purpose():
    pytest.importorskip("prophet")
    from prophet_kpi_forecaster.model import _derived_seed

    cfg = ForecastConfig(random_seed=42)
    history = pd.DataFrame(
        {"series_id": ["a", "a"], "timestamp": pd.date_range("2026-01-01", periods=2)}
    )
    a = _derived_seed(history, cfg, "predict")
    assert a == _derived_seed(history.copy(), cfg, "predict")
    assert a != _derived_seed(history.assign(series_id="b"), cfg, "predict")
    assert a != _derived_seed(history, cfg, "stan")
    assert a != _derived_seed(history.iloc[:1], cfg, "predict")


def test_real_prophet_seeded_forecasts_and_process_workers(tmp_path):
    pytest.importorskip("prophet")
    from prophet_kpi_forecaster.model import forecast_series
    from prophet_kpi_forecaster.pipeline import run_forecast

    raw = pd.read_csv(ROOT / "examples/sample_kpis.csv")
    cfg = ForecastConfig.from_json(ROOT / "examples/config.json").model_copy(
        update={"random_seed": 42, "uncertainty_samples": 50, "workers": 1}
    )
    history = prepare_data(raw.loc[raw["region"] == "north"], cfg)
    first = forecast_series(history, cfg.model_dump())
    np.random.random(100)
    second = forecast_series(history, cfg.model_dump())
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert np.isfinite(first[["lower", "upper"]].to_numpy()).all()
    sequential = run_forecast(
        ROOT / "examples/sample_kpis.csv", tmp_path / "seq.csv", cfg
    )
    parallel = run_forecast(
        ROOT / "examples/sample_kpis.csv",
        tmp_path / "par.csv",
        cfg.model_copy(update={"workers": 2}),
    )
    pd.testing.assert_frame_equal(sequential, parallel, check_exact=True)


def test_challenge_generator_is_repeatable_and_has_real_missing_timestamps(tmp_path):
    generator = ROOT / "scripts/generate_challenge_data.py"
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    for path in (a, b):
        subprocess.run([sys.executable, str(generator), str(path)], check=True)
    assert a.read_bytes() == b.read_bytes()
    frame = pd.read_csv(a, parse_dates=["timestamp"])
    counts = frame.groupby("region").size()
    assert set(counts.index) == {"seasonal", "trend", "level_shift", "noisy_gaps"}
    assert (counts.drop("noisy_gaps") == 42 * 24).all()
    assert 900 < counts["noisy_gaps"] < 42 * 24
    assert not frame.duplicated(["region", "metric", "timestamp"]).any()
    assert np.isfinite(frame["value"]).all()
    assert (frame["value"] >= 0).all()
    noisy = frame.loc[frame["region"] == "noisy_gaps"]
    assert noisy["timestamp"].min() == pd.Timestamp("2026-03-01")
    assert noisy["timestamp"].max() == pd.Timestamp("2026-04-11 23:00")
