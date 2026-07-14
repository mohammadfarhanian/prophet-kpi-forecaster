import argparse
import logging

from .config import ForecastConfig
from .pipeline import run_forecast


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Forecast grouped KPI time series with Prophet."
    )
    parser.add_argument("input", help="Input CSV or Parquet file")
    parser.add_argument("output", help="Output CSV or Parquet file")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the JSON configuration file",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = ForecastConfig.from_json(args.config)
    result = run_forecast(args.input, args.output, config)
    logging.getLogger(__name__).info(
        "Saved %s forecast rows to %s", len(result), args.output
    )
