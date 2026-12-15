import logging

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from prophet_kpi_forecaster.config import ForecastConfig
from prophet_kpi_forecaster.data import load_data, prepare_data


def cfg(**kwargs):
    return ForecastConfig(**{"minimum_history": 2, **kwargs})


def frame(values, timestamps=None, series="a"):
    if timestamps is None:
        timestamps = pd.date_range("2026-01-01", periods=len(values), freq="h")
    return pd.DataFrame({"series_id": series, "timestamp": timestamps, "value": values})


@pytest.mark.parametrize(
    "settings",
    [
        {"frequency": "not-a-frequency"},
        {"frequency": "0h"},
        {"frequency": "-1h"},
        {"horizon": 0},
        {"workers": -1},
        {"minimum_observed_history": 1},
        {"minimum_coverage": 1.01},
        {"minimum_coverage": -0.01},
        {"minimum_coverage": float("nan")},
        {"interval_width": 1},
        {"uncertainty_samples": -1},
        {"lower_bound": float("inf")},
        {"upper_bound": float("nan")},
        {"lower_bound": 2, "upper_bound": 1},
        {"weekly_seasonality": {"prior_scale": float("inf")}},
        {"weekly_seasonality": {"fourier_order": 0}},
        {"weekly_seasonality": {"typo": True}},
        {"unknown_field": 123},
        {"series_columns": ["forecast"]},
        {"timestamp_column": "upper"},
        {"timestamp_column": " "},
        {"value_column": ""},
        {"series_columns": ["series_id", "series_id"]},
        {"series_columns": ["timestamp"]},
        {"value_column": "timestamp"},
        {"fill_method": "unsupported"},
    ],
)
def test_invalid_config(settings):
    with pytest.raises(ValidationError):
        cfg(**settings)


@pytest.mark.parametrize("frequency", ["30min", "1h", "1D", "MS"])
def test_supported_frequency(frequency):
    assert cfg(frequency=frequency).frequency == frequency


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("interpolate", [10.0, 20.0, 30.0]),
        ("forward", [10.0, 10.0, 30.0]),
        ("zero", [10.0, 0.0, 30.0]),
        ("drop", [10.0, 30.0]),
    ],
)
def test_fill_methods_and_diagnostics(method, expected, caplog):
    caplog.set_level(logging.INFO)
    raw = frame([10.0, 30.0], pd.to_datetime(["2026-01-01 00:00", "2026-01-01 02:00"]))
    result = prepare_data(raw, cfg(fill_method=method))
    assert result["value"].tolist() == expected
    assert "observed=2, grid=3" in caplog.text
    assert f"prepared={len(expected)}, imputed={len(expected) - 2}" in caplog.text


def test_legacy_minimum_history_and_observed_threshold(caplog):
    raw = frame([10, 30], pd.to_datetime(["2026-01-01 00:00", "2026-01-01 09:00"]))
    assert len(prepare_data(raw, cfg(minimum_history=10))) == 10
    with pytest.raises(ValueError, match="No series"):
        prepare_data(raw, cfg(minimum_history=10, minimum_observed_history=3))
    assert "2 observed timestamps, minimum is 3" in caplog.text


@pytest.mark.parametrize("method", ["interpolate", "forward", "zero", "drop"])
def test_coverage_uses_full_grid_for_every_fill_method(method):
    raw = frame([10, 30], pd.to_datetime(["2026-01-01 00:00", "2026-01-01 09:00"]))
    assert not prepare_data(raw, cfg(fill_method=method, minimum_coverage=0.2)).empty
    with pytest.raises(ValueError, match="No series"):
        prepare_data(raw, cfg(fill_method=method, minimum_coverage=0.21))


def test_duplicate_and_nonfinite_observations_do_not_inflate_history():
    raw = frame(
        [10, 20, np.inf, "bad", 40],
        pd.to_datetime(
            [
                "2026-01-01 00:00",
                "2026-01-01 00:00",
                "2026-01-01 01:00",
                "2026-01-01 02:00",
                "2026-01-01 03:00",
            ]
        ),
    )
    result = prepare_data(raw, cfg(minimum_coverage=0.5))
    assert result["value"].iloc[0] == 15
    assert result["value"].iloc[-1] == 40
    with pytest.raises(ValueError, match="No series"):
        prepare_data(raw, cfg(minimum_observed_history=3))


def test_skips_only_insufficient_series(caplog):
    raw = pd.concat(
        [frame([1, np.nan, 3], series="sparse"), frame([1, 2, 3], series="good")]
    )
    result = prepare_data(raw, cfg(minimum_observed_history=3))
    assert result["series_id"].unique().tolist() == ["good"]
    assert "sparse" in caplog.text


def test_empty_and_duplicate_columns():
    with pytest.raises(ValueError, match="empty"):
        prepare_data(frame([]), cfg())
    raw = frame([1, 2])
    raw.columns = ["series_id", "timestamp", "timestamp"]
    with pytest.raises(ValueError, match="duplicate column"):
        prepare_data(raw, cfg())


@pytest.mark.parametrize("identifier", [None, "", "  "])
def test_missing_or_blank_identifier(identifier):
    raw = frame([1, 2])
    raw.loc[0, "series_id"] = identifier
    with pytest.raises(ValueError, match="missing series identifiers"):
        prepare_data(raw, cfg())


def test_missing_required_column():
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_data(frame([1, 2]).drop(columns="value"), cfg())


def test_all_missing_series():
    with pytest.raises(ValueError, match="No series"):
        prepare_data(frame([np.nan, np.inf]), cfg())


def test_mixed_timezone_and_invalid_timestamp(caplog):
    raw = frame(
        [1, 2, 3, 99],
        [
            "2026-01-01T01:00:00+01:00",
            "2026-01-01 01:00:00",
            "2026-01-01T02:00:00Z",
            "invalid",
        ],
    )
    result = prepare_data(raw, cfg())
    assert result["timestamp"].tolist() == list(
        pd.date_range("2026-01-01", periods=3, freq="h")
    )
    assert result["value"].tolist() == [1, 2, 3]
    assert "invalid timestamps" in caplog.text


def test_csv_duplicate_header_rejected(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text(
        "series_id,timestamp,value,value\na,2026-01-01,1,2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate CSV column"):
        load_data(path)


def test_csv_roundtrip(tmp_path):
    raw = frame([1, 2])
    path = tmp_path / "input.csv"
    raw.to_csv(path, index=False)
    pd.testing.assert_frame_equal(
        prepare_data(load_data(path), cfg()), raw, check_dtype=False
    )


def test_optional_parquet_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")
    raw = frame([1, 2])
    path = tmp_path / "input.parquet"
    raw.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(load_data(path), raw)


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="CSV or Parquet"):
        load_data(tmp_path / "input.txt")
