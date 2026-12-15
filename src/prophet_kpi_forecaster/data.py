import csv
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ForecastConfig

logger = logging.getLogger(__name__)


def load_data(path: str | Path) -> pd.DataFrame:
    input_path = Path(path)
    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        # pandas renames repeated CSV headers, hiding ambiguous input columns.
        with input_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(
                (
                    row
                    for row in reader
                    if row and not (len(row) == 1 and not row[0].strip())
                ),
                [],
            )
        duplicates = [name for name, count in Counter(header).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate CSV column names: {duplicates}")
        return pd.read_csv(input_path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(input_path)

    raise ValueError("Input must be a CSV or Parquet file")


def normalize_observations(frame: pd.DataFrame, config: ForecastConfig) -> pd.DataFrame:
    """Normalize and aggregate by timestamp without imputing observations."""
    if not frame.columns.is_unique:
        raise ValueError("Input contains duplicate column names")
    if frame.empty:
        raise ValueError("Input dataset is empty")
    required = config.series_columns + [
        config.timestamp_column,
        config.value_column,
    ]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = frame[required].copy()
    data[config.timestamp_column] = pd.to_datetime(
        data[config.timestamp_column], errors="coerce", utc=True, format="mixed"
    ).dt.tz_convert(None)
    data[config.value_column] = pd.to_numeric(
        data[config.value_column], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    invalid_timestamps = int(data[config.timestamp_column].isna().sum())
    if invalid_timestamps:
        logger.warning("Dropping %s rows with invalid timestamps", invalid_timestamps)
        data = data.dropna(subset=[config.timestamp_column])

    identifiers = data[config.series_columns]
    blank_keys = identifiers.map(lambda x: isinstance(x, str) and not x.strip())
    missing_series_keys = int((identifiers.isna() | blank_keys).any(axis=1).sum())
    if missing_series_keys:
        raise ValueError(
            f"Found {missing_series_keys} rows with missing series identifiers"
        )

    group_columns = config.series_columns + [config.timestamp_column]
    data = (
        data.groupby(group_columns, as_index=False, dropna=False)[config.value_column]
        .mean()
        .sort_values(group_columns)
    )

    data[config.value_column] = data[config.value_column].replace(
        [np.inf, -np.inf], np.nan
    )
    return data


def prepare_data(frame: pd.DataFrame, config: ForecastConfig) -> pd.DataFrame:
    data = normalize_observations(frame, config)
    prepared = []
    grouper = (
        config.series_columns[0]
        if len(config.series_columns) == 1
        else config.series_columns
    )
    for key, series in data.groupby(grouper, sort=False, dropna=False):
        # Count finite distinct timestamps after the existing mean aggregation.
        series = series.copy()
        series[config.value_column] = series[config.value_column].replace(
            [np.inf, -np.inf], np.nan
        )
        regular = _regularize_series(series, config)
        if regular is None:
            continue
        if len(regular) < config.minimum_history:
            logger.warning(
                "Skipping series %s: %s rows after preparation, minimum is %s",
                key,
                len(regular),
                config.minimum_history,
            )
            continue
        prepared.append(regular)

    if not prepared:
        raise ValueError("No series contains enough usable history to forecast")

    return pd.concat(prepared, ignore_index=True)


def _regularize_series(
    series: pd.DataFrame,
    config: ForecastConfig,
) -> pd.DataFrame | None:
    timestamp = config.timestamp_column
    value = config.value_column

    metadata = {column: series.iloc[0][column] for column in config.series_columns}
    indexed = series.set_index(timestamp)[[value]].sort_index()
    full_index = pd.date_range(
        start=indexed.index.min(),
        end=indexed.index.max(),
        freq=config.frequency,
    )
    off_grid = indexed.index.difference(full_index)
    if len(off_grid):
        examples = ", ".join(str(ts) for ts in off_grid[:3])
        raise ValueError(
            f"Series {metadata} contains {len(off_grid)} off-grid timestamp(s) "
            f"for frequency {config.frequency!r}: {examples}. "
            "Align or explicitly aggregate observations before forecasting."
        )
    observed = int(indexed[value].notna().sum())
    coverage = observed / len(full_index) if len(full_index) else 0.0
    if observed < config.minimum_observed_history:
        logger.warning(
            "Skipping series %s: %s observed timestamps, minimum is %s",
            metadata,
            observed,
            config.minimum_observed_history,
        )
        return None
    if coverage < config.minimum_coverage:
        logger.warning(
            "Skipping series %s: observed coverage %.4f, minimum is %.4f",
            metadata,
            coverage,
            config.minimum_coverage,
        )
        return None

    indexed = indexed.reindex(full_index)

    if config.fill_method == "interpolate":
        indexed[value] = indexed[value].interpolate(method="time").ffill().bfill()
    elif config.fill_method == "forward":
        indexed[value] = indexed[value].ffill().bfill()
    elif config.fill_method == "zero":
        indexed[value] = indexed[value].fillna(0)
    else:
        indexed = indexed.dropna(subset=[value])

    indexed = indexed.dropna(subset=[value])
    logger.info(
        "Series %s: observed=%s, grid=%s, prepared=%s, imputed=%s, coverage=%.4f",
        metadata,
        observed,
        len(full_index),
        len(indexed),
        len(indexed) - observed,
        coverage,
    )
    indexed.index.name = timestamp
    result = indexed.reset_index()
    for column, column_value in metadata.items():
        result[column] = column_value

    return result[config.series_columns + [timestamp, value]]
