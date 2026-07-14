from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator


class SeasonalityConfig(BaseModel):
    enabled: bool = True
    fourier_order: int = Field(default=3, ge=1)
    prior_scale: float = Field(default=0.01, gt=0)


class ForecastConfig(BaseModel):
    timestamp_column: str = "timestamp"
    value_column: str = "value"
    series_columns: list[str] = Field(default_factory=lambda: ["series_id"])
    frequency: str = "1h"
    horizon: int = Field(default=24, ge=1)
    interval_width: float = Field(default=0.95, gt=0, lt=1)
    uncertainty_samples: int = Field(default=500, ge=0)
    minimum_history: int = Field(default=48, ge=2)
    workers: int = Field(default=0, ge=0)
    lower_bound: float | None = None
    upper_bound: float | None = None
    fill_method: str = "interpolate"
    weekly_seasonality: SeasonalityConfig = Field(default_factory=SeasonalityConfig)

    @field_validator("series_columns")
    @classmethod
    def validate_series_columns(cls, columns: list[str]) -> list[str]:
        cleaned = [column.strip() for column in columns if column.strip()]
        if not cleaned:
            raise ValueError("series_columns must contain at least one column")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("series_columns must not contain duplicates")
        return cleaned

    @field_validator("fill_method")
    @classmethod
    def validate_fill_method(cls, value: str) -> str:
        allowed = {"interpolate", "forward", "zero", "drop"}
        if value not in allowed:
            options = ", ".join(sorted(allowed))
            raise ValueError(f"fill_method must be one of: {options}")
        return value

    @model_validator(mode="after")
    def validate_columns_and_bounds(self) -> "ForecastConfig":
        if self.timestamp_column == self.value_column:
            raise ValueError("timestamp_column and value_column must be different")

        reserved = {self.timestamp_column, self.value_column}
        overlap = reserved.intersection(self.series_columns)
        if overlap:
            columns = ", ".join(sorted(overlap))
            raise ValueError(f"series_columns overlaps data columns: {columns}")

        if (
            self.lower_bound is not None
            and self.upper_bound is not None
            and self.lower_bound >= self.upper_bound
        ):
            raise ValueError("lower_bound must be smaller than upper_bound")
        return self

    @classmethod
    def from_json(cls, path: str | Path) -> "ForecastConfig":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
