import pandas as pd
from prophet import Prophet

from .config import ForecastConfig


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

    model.fit(history)
    future = model.make_future_dataframe(
        periods=config.horizon,
        freq=config.frequency,
        include_history=False,
    )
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
