import hashlib
import json
from contextlib import contextmanager

import numpy as np
import pandas as pd
from prophet import Prophet

from .config import ForecastConfig


def _derived_seed(series: pd.DataFrame, config: ForecastConfig, purpose: str) -> int:
    """Stable nonzero seed for one series, training endpoint and purpose."""
    identity = [str(series.iloc[0][column]) for column in config.series_columns]
    payload = json.dumps(
        [
            config.random_seed,
            identity,
            str(series[config.timestamp_column].max()),
            purpose,
        ],
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1) + 1


@contextmanager
def _numpy_seed(seed: int):
    """Restore the legacy global NumPy RNG even if prediction fails."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(state)


def forecast_series(
    series: pd.DataFrame,
    config_data: dict,
) -> pd.DataFrame:
    config = ForecastConfig.model_validate(config_data)
    timestamp = config.timestamp_column
    value = config.value_column

    history = series[[timestamp, value]].rename(columns={timestamp: "ds", value: "y"})

    weekly = config.weekly_seasonality
    model = Prophet(
        interval_width=config.interval_width,
        uncertainty_samples=config.uncertainty_samples,
        weekly_seasonality=False,
    )
    if weekly.enabled:
        model.add_seasonality(
            name="weekly",
            period=7,
            fourier_order=weekly.fourier_order,
            prior_scale=weekly.prior_scale,
        )

    if config.random_seed is None:
        model.fit(history)
    else:
        with _numpy_seed(_derived_seed(series, config, "fit")):
            model.fit(history, seed=_derived_seed(series, config, "stan"))
    future = model.make_future_dataframe(
        periods=config.horizon,
        freq=config.frequency,
        include_history=False,
    )
    if config.random_seed is None:
        prediction = model.predict(future)
    else:
        with _numpy_seed(_derived_seed(series, config, "predict")):
            prediction = model.predict(future)
    if config.uncertainty_samples == 0:
        prediction = prediction.assign(yhat_lower=float("nan"), yhat_upper=float("nan"))
    forecast = prediction[["ds", "yhat_lower", "yhat", "yhat_upper"]].copy()
    forecast = forecast.rename(
        columns={
            "ds": timestamp,
            "yhat_lower": "lower",
            "yhat": "forecast",
            "yhat_upper": "upper",
        }
    )

    for column in config.series_columns:
        forecast[column] = series.iloc[0][column]

    _apply_bounds(forecast, config)
    return forecast[config.series_columns + [timestamp, "lower", "forecast", "upper"]]


def _apply_bounds(frame: pd.DataFrame, config: ForecastConfig) -> None:
    forecast_columns = ["lower", "forecast", "upper"]
    if config.lower_bound is not None:
        frame[forecast_columns] = frame[forecast_columns].clip(lower=config.lower_bound)
    if config.upper_bound is not None:
        frame[forecast_columns] = frame[forecast_columns].clip(upper=config.upper_bound)
