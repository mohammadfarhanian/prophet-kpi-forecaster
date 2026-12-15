"""Regenerate synthetic accuracy evidence and plots from a clean source revision."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("prophet", "last_value", "daily_naive", "weekly_naive")
LABELS = {
    "prophet": "Prophet",
    "last_value": "Last value",
    "daily_naive": "Daily naive",
    "weekly_naive": "Weekly naive",
}
KEYS = ["series", "origin", "timestamp"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run_script(name, *args):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
        cwd=ROOT,
        check=True,
    )


def read_evaluation(directory):
    """Independently check the published denominators and point/interval metrics."""
    metrics = json.loads((directory / "metrics.json").read_text())
    predictions = pd.read_csv(
        directory / "predictions.csv", parse_dates=["origin", "timestamp"]
    )
    folds = pd.read_csv(directory / "folds.csv")
    if set(predictions["method"]) != set(METHODS):
        raise ValueError("Unexpected evaluation methods")
    if predictions.duplicated([*KEYS, "method"]).any():
        raise ValueError("Duplicate prediction keys")
    if not (predictions["timestamp"] > predictions["origin"]).all():
        raise ValueError("Invalid forecast timestamp")
    for key, column in [
        ("scheduled_targets", "scheduled"),
        ("observed_targets", "observed_targets"),
        ("common_scored_targets", "scored_targets"),
    ]:
        if metrics[key] != int(folds[column].sum()):
            raise ValueError(f"Fold total mismatch: {key}")
    if metrics["folds_scored"] != int((folds["status"] == "scored").sum()) or metrics[
        "folds_total"
    ] != len(folds):
        raise ValueError("Fold count mismatch")
    scored = predictions.loc[predictions["scored"]].copy()
    reference = (
        scored.loc[scored["method"] == "prophet", [*KEYS, "actual"]]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    if len(reference) != metrics["common_scored_targets"] or reference.empty:
        raise ValueError("Unexpected common target count")
    for method in METHODS:
        rows = (
            scored.loc[scored["method"] == method]
            .sort_values(KEYS)
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(rows[[*KEYS, "actual"]], reference)
        m = next(
            item["pooled"] for item in metrics["aggregate"] if item["method"] == method
        )
        actual = rows["actual"].to_numpy()
        error = rows["prediction"].to_numpy() - actual
        if not np.isfinite(error).all() or m["n"] != len(rows):
            raise ValueError("Invalid scored predictions")
        np.testing.assert_allclose(
            [m["mae"], m["rmse"], m["bias"]],
            [np.abs(error).mean(), np.sqrt(np.mean(error**2)), error.mean()],
            rtol=1e-10,
            atol=1e-10,
        )
        scale = rows["mase_scale"].to_numpy()
        usable = np.isfinite(scale) & (scale > 0)
        if m["mase_n"] != int(usable.sum()):
            raise ValueError("MASE denominator mismatch")
        if usable.any():
            np.testing.assert_allclose(
                m["mase"], np.mean(np.abs(error[usable]) / scale[usable]), rtol=1e-10
            )
        if method == "prophet":
            low, high = rows["lower"].to_numpy(), rows["upper"].to_numpy()
            if not (
                np.isfinite(low).all()
                and np.isfinite(high).all()
                and (low <= high).all()
            ):
                raise ValueError("Invalid Prophet intervals")
            covered = (actual >= low) & (actual <= high)
            if m["covered"] != int(covered.sum()) or m["interval_n"] != len(rows):
                raise ValueError("Interval count mismatch")
            np.testing.assert_allclose(
                [m["coverage"], m["interval_width"]],
                [covered.mean(), (high - low).mean()],
                rtol=1e-10,
            )
    return metrics, predictions


def plot_forecast(raw, predictions, region, origin, destination):
    """Display genuine observed history and one predefined evaluation origin."""
    selected = predictions.loc[
        predictions["series"].map(lambda value: json.loads(value)["region"] == region)
    ]
    selected = selected.loc[selected["origin"] == pd.Timestamp(origin)]
    model = selected.loc[selected["method"] == "prophet"].sort_values("timestamp")
    if model.empty:
        raise ValueError(f"Requested fold not found: {region}, {origin}")
    baseline = selected.loc[selected["method"] == "weekly_naive"].sort_values(
        "timestamp"
    )
    history = (
        raw.loc[(raw["region"] == region) & (raw["timestamp"] <= pd.Timestamp(origin))]
        .sort_values("timestamp")
        .tail(168)
    )
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.plot(
        history["timestamp"],
        history["value"],
        label="Observed training history",
        color="#60758b",
        linewidth=1.2,
    )
    ax.axvline(
        pd.Timestamp(origin), color="#555555", linestyle=":", label="Forecast origin"
    )
    ax.plot(
        model["timestamp"],
        model["actual"],
        label="Observed targets",
        color="#222222",
        marker=".",
    )
    ax.plot(
        model["timestamp"],
        model["prediction"],
        label="Prophet",
        color="#167b86",
        linewidth=2,
    )
    ax.fill_between(
        model["timestamp"],
        model["lower"],
        model["upper"],
        color="#167b86",
        alpha=0.16,
        label="95% nominal interval",
    )
    ax.plot(
        baseline["timestamp"],
        baseline["prediction"],
        label="Weekly naive",
        color="#b16c27",
        linestyle="--",
    )
    ax.set(
        title=f"Synthetic {region.replace('_', ' ')} KPI | 24-hour forecast",
        ylabel="Request count",
    )
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_comparison(results, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (name, metrics) in zip(axes, results.items(), strict=True):
        values = {row["method"]: row["pooled"]["mae"] for row in metrics["aggregate"]}
        order = sorted(values, key=values.get)
        bars = ax.barh(
            [LABELS[m] for m in order],
            [values[m] for m in order],
            color=["#167b86" if m == "prophet" else "#8c9aaa" for m in order],
        )
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xlim(0, max(values.values()) * 1.22)
        ax.set(title=name.capitalize(), xlabel="Pooled MAE (lower is better)")
    fig.suptitle("Rolling-origin evaluation | synthetic KPI data")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_coverage(results, destination):
    rows = [
        (f"{name}: {json.loads(row['series'])['region']}", row["coverage"] * 100)
        for name, metrics in results.items()
        for row in metrics["per_series"]
        if row["method"] == "prophet"
    ]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.barh([row[0] for row in rows], [row[1] for row in rows], color="#6489ad")
    ax.invert_yaxis()
    ax.axvline(95, color="#b16c27", linestyle="--", label="95% nominal")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(
        xlim=(0, 108),
        xlabel="Empirical interval coverage (%)",
        title="Coverage varies by synthetic scenario",
    )
    ax.legend(loc="lower right")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if git("status", "--porcelain"):
        raise SystemExit("Commit source changes before generating evidence")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plt.switch_backend("Agg")
    original = ROOT / "examples/sample_kpis.csv"
    challenge = output / "challenge.csv"
    run_script("generate_challenge_data.py", challenge)
    config = ROOT / "examples/config.json"
    results = {}
    comparisons = []
    lines = [
        "# Synthetic forecasting evaluation",
        "",
        "All results use generated data, not customer observations. The original fixture was previously inspected; the challenge scenario is a separate characterization experiment, not real-world validation.",
        "",
        "| Dataset | Method | n | MAE | RMSE | MASE | Coverage |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, path, initial, region, origin in [
        ("original", original, 336, "north", "2026-01-27 23:00:00"),
        ("challenge", challenge, 504, "level_shift", "2026-03-28 23:00:00"),
    ]:
        destination = output / name
        run_script(
            "run_backtest.py",
            path,
            destination,
            "--config",
            config,
            "--initial-history",
            initial,
            "--step",
            24,
            "--seed",
            42,
            "--comparable-units",
        )
        metrics, predictions = read_evaluation(destination)
        results[name] = metrics
        for row in metrics["aggregate"]:
            m = row["pooled"]
            comparisons.append({"dataset": name, "method": row["method"], **m})
            coverage = "—" if m["coverage"] is None else f"{m['coverage']:.2%}"
            lines.append(
                f"| {name} | {LABELS[row['method']]} | {m['n']} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['mase']:.4f} | {coverage} |"
            )
        raw = pd.read_csv(path, parse_dates=["timestamp"])
        plot_forecast(raw, predictions, region, origin, output / f"forecast_{name}.png")
    pd.DataFrame(comparisons).to_csv(output / "model_comparison.csv", index=False)
    plot_comparison(results, output / "model_comparison.png")
    plot_coverage(results, output / "interval_coverage.png")
    lines += ["", "## Interpretation", ""]
    for name, metrics in results.items():
        by_method = {row["method"]: row["pooled"] for row in metrics["aggregate"]}
        _, best = min((by_method[m]["mae"], m) for m in METHODS if m != "prophet")
        improvement = 100 * (1 - by_method["prophet"]["mae"] / by_method[best]["mae"])
        lines.append(
            f"- {name.capitalize()}: {improvement:.2f}% relative MAE reduction against {LABELS[best]} (negative means worse). {metrics['folds_scored']}/{metrics['folds_total']} folds; {metrics['common_scored_targets']}/{metrics['scheduled_targets']} scheduled targets scored, {metrics['observed_targets']} observed. Nominal interval coverage 95%; empirical {by_method['prophet']['coverage']:.2%}."
        )
    lines += [
        "",
        "The common-target filter excludes missing actuals and targets unavailable to any baseline; this can underrepresent difficult missing-data periods. Intervals are not guarantees, especially under abrupt level shifts. MASE uses a 24-hour training-only scale. Raw-unit pooled metrics are appropriate here because all series share the same KPI units. No model tuning was performed against the challenge data.",
        "",
        "See the CSV/JSON artifacts for per-series metrics, folds, predictions and exact settings.",
    ]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(config, output / "forecast_config.json")
    provenance = {
        "source_commit": git("rev-parse", "HEAD"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "forecast_seed": 42,
        "challenge_seed": 20261215,
        "original_sha256": digest(original),
        "challenge_sha256": digest(challenge),
        "lock_sha256": digest(ROOT / "uv.lock"),
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "prophet",
                "cmdstanpy",
                "pydantic",
                "matplotlib",
            )
        },
        "files": {
            p.relative_to(output).as_posix(): digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Accuracy evidence generated and checked: {output}")


if __name__ == "__main__":
    main()
