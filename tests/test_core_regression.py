from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prophet_kpi_forecaster.config import ForecastConfig
from prophet_kpi_forecaster.data import prepare_data
from prophet_kpi_forecaster.model import forecast_series


def config(**kwargs):
    return ForecastConfig(minimum_history=2, **kwargs)


@pytest.mark.parametrize("fill_method", ["interpolate", "forward", "zero", "drop"])
def test_off_grid_observation_rejected(fill_method):
    frame = pd.DataFrame(
        {
            "series_id": ["a", "a", "a"],
            "timestamp": pd.to_datetime(
                ["2026-01-01 08:00", "2026-01-01 09:15", "2026-01-01 10:00"]
            ),
            "value": [10.0, 100.0, 30.0],
        }
    )
    with pytest.raises(ValueError, match="off-grid timestamp"):
        prepare_data(frame, config(fill_method=fill_method))


def test_aligned_history_preserves_mean_aggregation_and_interpolation():
    frame = pd.DataFrame(
        {
            "series_id": ["a", "a", "a"],
            "timestamp": pd.to_datetime(
                ["2026-01-01 08:15", "2026-01-01 08:15", "2026-01-01 10:15"]
            ),
            "value": [10.0, 14.0, 20.0],
        }
    )
    prepared = prepare_data(frame, config())
    assert prepared["value"].tolist() == [12.0, 16.0, 20.0]
    assert prepared["timestamp"].tolist() == list(
        pd.date_range("2026-01-01 08:15", periods=3, freq="h")
    )


@pytest.mark.parametrize("samples", [0, 20])
def test_real_prophet_forecast_output(samples):
    examples = Path(__file__).resolve().parents[1] / "examples"
    cfg = ForecastConfig.from_json(examples / "config.json")
    cfg = cfg.model_copy(update={"uncertainty_samples": samples})
    raw = pd.read_csv(examples / "sample_kpis.csv")
    history = prepare_data(raw.loc[raw["region"] == "north"], cfg)
    result = forecast_series(history, cfg.model_dump())
    assert result.columns.tolist() == [
        "region",
        "metric",
        "timestamp",
        "lower",
        "forecast",
        "upper",
    ]
    assert len(result) == cfg.horizon
    assert result["region"].eq("north").all()
    assert result["metric"].eq("request_count").all()
    assert result["timestamp"].tolist() == list(
        pd.date_range("2026-01-29", periods=24, freq="h")
    )
    assert np.isfinite(result["forecast"]).all()
    if samples == 0:
        assert result[["lower", "upper"]].isna().to_numpy().all()
    else:
        assert np.isfinite(result[["lower", "upper"]].to_numpy()).all()
        assert result["lower"].le(result["upper"]).all()
    assert result["forecast"].ge(0).all()
