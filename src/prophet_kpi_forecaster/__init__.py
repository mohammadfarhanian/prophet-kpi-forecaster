"""Grouped time-series forecasting with Prophet."""

from .config import ForecastConfig
from .pipeline import run_forecast

__all__ = ["ForecastConfig", "run_forecast"]
