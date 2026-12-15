import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .config import ForecastConfig
from .data import load_data, prepare_data
from .model import forecast_series

logger = logging.getLogger(__name__)


def run_forecast(
    input_path: str | Path,
    output_path: str | Path,
    config: ForecastConfig,
) -> pd.DataFrame:
    frame = prepare_data(load_data(input_path), config)
    groups = _split_series(frame, config.series_columns)
    worker_count = _worker_count(config.workers, len(groups))

    logger.info(
        "Forecasting %s series with %s worker%s",
        len(groups),
        worker_count,
        "" if worker_count == 1 else "s",
    )

    if worker_count == 1:
        forecasts = [
            _forecast_one(group, config.model_dump(), index)
            for index, group in enumerate(groups)
        ]
    else:
        forecasts = _forecast_in_parallel(groups, config, worker_count)

    result = pd.concat(forecasts, ignore_index=True)
    result = result.sort_values(
        config.series_columns + [config.timestamp_column]
    ).reset_index(drop=True)
    _save_result(result, output_path)
    return result


def _split_series(
    frame: pd.DataFrame,
    series_columns: list[str],
) -> list[pd.DataFrame]:
    grouper = series_columns[0] if len(series_columns) == 1 else series_columns
    return [
        group.copy() for _, group in frame.groupby(grouper, sort=False, dropna=False)
    ]


def _worker_count(requested: int, number_of_series: int) -> int:
    available = os.cpu_count() or 1
    workers = requested or available
    return max(1, min(workers, number_of_series))


def _forecast_one(group: pd.DataFrame, config_data: dict, index: int) -> pd.DataFrame:
    """Keep the batch fail-fast and attach a stable group index to model errors."""
    try:
        return forecast_series(group, config_data)
    except Exception as exc:
        raise RuntimeError(f"Forecast failed for series index {index}") from exc


def _forecast_in_parallel(
    groups: list[pd.DataFrame],
    config: ForecastConfig,
    worker_count: int,
) -> list[pd.DataFrame]:
    forecasts = []
    config_data = config.model_dump()

    with ProcessPoolExecutor(
        max_workers=worker_count, mp_context=mp.get_context("spawn")
    ) as executor:
        futures = {
            executor.submit(_forecast_one, group, config_data, index): index
            for index, group in enumerate(groups)
        }
        ordered_results = {}
        for future in as_completed(futures):
            index = futures[future]
            try:
                ordered_results[index] = future.result()
            except Exception as exc:
                # Also covers a worker process or serialization failure.
                raise RuntimeError(
                    f"Parallel forecast failed for series index {index}"
                ) from exc

    for index in range(len(groups)):
        forecasts.append(ordered_results[index])
    return forecasts


def _save_result(frame: pd.DataFrame, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        frame.to_parquet(path, index=False)
    else:
        raise ValueError("Output must be a CSV or Parquet file")
