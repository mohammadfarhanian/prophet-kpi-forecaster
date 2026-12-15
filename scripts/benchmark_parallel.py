"""Measure end-to-end CLI latency for fixed synthetic workloads and worker counts."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["region", "metric", "timestamp"]
VALUES = ["lower", "forecast", "upper"]


def make_input(series_count):
    rng = np.random.default_rng(20261216)
    t = np.arange(672)
    timestamps = pd.date_range("2026-01-01", periods=len(t), freq="1h")
    frames = []
    for i in range(series_count):
        value = (
            100
            + i * 3
            + 15 * np.sin(2 * np.pi * t / 24)
            + 6 * np.cos(2 * np.pi * t / 168)
            + rng.normal(0, 4, len(t))
        )
        frames.append(
            pd.DataFrame(
                {
                    "region": f"series_{i:03d}",
                    "metric": "request_count",
                    "timestamp": timestamps,
                    "value": value.round(2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def validate_forecast(frame, count, reference=None):
    if list(frame.columns) != [*KEYS, *VALUES] or len(frame) != count * 24:
        raise ValueError("Unexpected forecast schema or row count")
    if frame.duplicated(KEYS).any() or not np.isfinite(frame[VALUES].to_numpy()).all():
        raise ValueError("Duplicate or invalid forecasts")
    if (
        not (frame["lower"] <= frame["upper"]).all()
        or not (frame[VALUES].to_numpy() >= 0).all()
    ):
        raise ValueError("Invalid forecast bounds")
    if set(frame["region"]) != {f"series_{i:03d}" for i in range(count)} or set(
        frame["metric"]
    ) != {"request_count"}:
        raise ValueError("Unexpected series identifiers")
    expected = pd.date_range("2026-01-29", periods=24, freq="h")
    for _, group in frame.groupby(["region", "metric"]):
        if not pd.DatetimeIndex(pd.to_datetime(group["timestamp"])).equals(expected):
            raise ValueError("Unexpected forecast timestamps or ordering")
    if reference is not None:
        pd.testing.assert_frame_equal(frame[KEYS], reference[KEYS])
        np.testing.assert_allclose(
            frame[VALUES], reference[VALUES], rtol=1e-6, atol=1e-6
        )


def summarize(rows):
    summary = []
    for count, workload in rows.groupby("series_count", sort=True):
        reference = statistics.median(workload.loc[workload["workers"] == 1, "seconds"])
        for workers, group in workload.groupby("workers", sort=True):
            median = statistics.median(group["seconds"])
            summary.append(
                {
                    "series_count": int(count),
                    "workers": int(workers),
                    "repeats": len(group),
                    "median_seconds": median,
                    "min_seconds": min(group["seconds"]),
                    "max_seconds": max(group["seconds"]),
                    "speedup": reference / median,
                }
            )
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two measured runs are required")
    if subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip():
        raise SystemExit("Commit source changes before benchmarking")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "examples/config.json").read_text())
    config["random_seed"] = 42
    threads = dict.fromkeys(
        (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ),
        "1",
    )
    environment = {**os.environ, **threads}
    rows = []
    inputs = {}
    for count in (2, 24):
        workload = out / f"series_{count}"
        workload.mkdir()
        source = workload / "input.csv"
        make_input(count).to_csv(source, index=False)
        inputs[str(count)] = hashlib.sha256(source.read_bytes()).hexdigest()
        worker_counts = [w for w in (1, 2, 4) if w <= count]
        reference = None
        # One unmeasured warmup per configuration; rotate measured execution order.
        for repeat in range(args.repeats + 1):
            shift = max(0, repeat - 1) % len(worker_counts)
            for workers in worker_counts[shift:] + worker_counts[:shift]:
                settings = workload / f"config_{workers}.json"
                settings.write_text(
                    json.dumps({**config, "workers": workers}, indent=2) + "\n"
                )
                destination = workload / f"forecast_{workers}.csv"
                command = [
                    sys.executable,
                    "-m",
                    "prophet_kpi_forecaster",
                    str(source),
                    str(destination),
                    "--config",
                    str(settings),
                ]
                start = time.perf_counter()
                process = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                seconds = time.perf_counter() - start
                if process.returncode:
                    raise RuntimeError(process.stderr[-4000:])
                forecast = pd.read_csv(destination)
                validate_forecast(forecast, count, reference)
                if reference is None:
                    reference = forecast.copy()
                if repeat:
                    rows.append(
                        {
                            "series_count": count,
                            "workers": workers,
                            "repeat": repeat,
                            "seconds": seconds,
                            "successful_series": count,
                            "forecast_rows": len(forecast),
                        }
                    )
                    print(
                        f"series={count}, workers={workers}, repeat={repeat}, seconds={seconds:.3f}",
                        flush=True,
                    )
    measurements = pd.DataFrame(rows)
    measurements.to_csv(out / "measurements.csv", index=False)
    summary = summarize(measurements)
    summary.to_csv(out / "summary.csv", index=False)
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, (count, group) in zip(axes, summary.groupby("series_count"), strict=True):
        bars = ax.bar(
            group["workers"].astype(str), group["median_seconds"], color="#6489ad"
        )
        ax.bar_label(bars, fmt="%.2fs", padding=3)
        ax.set_ylim(0, group["max_seconds"].max() * 1.25)
        ax.set(
            title=f"{count} independent series",
            xlabel="Worker count",
            ylabel="Median wall-clock seconds",
        )
    fig.suptitle("Spawn-based pipeline | startup, fitting and file I/O included")
    fig.savefig(out / "parallel_runtime.png", dpi=150)
    plt.close(fig)
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    provenance = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "threads_per_library": threads,
        "input_seed": 20261216,
        "forecast_seed": 42,
        "input_sha256": inputs,
        "lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "repeats": args.repeats,
        "warmups_per_configuration": 1,
        "timing_scope": "subprocess wall time including startup, preprocessing, model fitting, prediction and CSV output; verification excluded",
        "comparison_tolerance": {"rtol": 1e-6, "atol": 1e-6},
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
