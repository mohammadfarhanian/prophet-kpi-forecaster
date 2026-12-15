"""Run an expanding-window benchmark and write machine-readable evidence."""

import argparse
import json
from pathlib import Path

from prophet_kpi_forecaster.config import ForecastConfig
from prophet_kpi_forecaster.data import load_data
from prophet_kpi_forecaster.evaluation import BacktestConfig, run_backtest, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--initial-history", type=int, default=336)
    parser.add_argument("--step", type=int, default=24)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--mase-lag", type=int)
    parser.add_argument("--seed", type=int, help="Override forecast random_seed")
    parser.add_argument(
        "--comparable-units",
        action="store_true",
        help="Allow aggregate metrics in original KPI units",
    )
    args = parser.parse_args()
    cfg = ForecastConfig.from_json(args.config)
    if args.seed is not None:
        cfg = ForecastConfig.model_validate(
            {**cfg.model_dump(), "random_seed": args.seed}
        )
    options = BacktestConfig(
        args.initial_history, args.step, args.max_folds, args.mase_lag
    )
    result = run_backtest(load_data(args.input), cfg, options)
    summary = summarize(result, comparable_units=args.comparable_units)
    summary["configuration"] = cfg.model_dump(mode="json")
    summary["evaluation"] = vars(options)
    args.output.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(args.output / "predictions.csv", index=False)
    result.folds.to_csv(args.output / "folds.csv", index=False)
    (args.output / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Folds scored: {summary['folds_scored']}/{summary['folds_total']}")
    print(
        f"Common observed targets per method: {summary['common_scored_targets']}/{summary['observed_targets']}"
    )
    print("\nMethod              n       MAE      RMSE      MASE  Coverage")

    def display(value):
        return "--" if value is None else f"{value:.4f}"

    for row in summary["aggregate"]:
        m = row["pooled"]
        print(
            f"{row['method']:16} {m['n']:5} {display(m['mae']):>9} {display(m['rmse']):>9} {display(m['mase']):>9} {display(m['coverage']):>9}"
        )
    print(f"Wrote evaluation evidence to {args.output}")
    if not summary["common_scored_targets"]:
        raise SystemExit("No common scored targets; inspect folds.csv")


if __name__ == "__main__":
    main()
