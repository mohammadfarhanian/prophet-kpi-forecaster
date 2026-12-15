"""Check archived synthetic experiment evidence without fitting models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.benchmark_parallel import summarize, validate_forecast
from scripts.build_evidence import read_evaluation

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(directory):
    manifest = directory / "SHA256SUMS"
    actual = {
        p.relative_to(directory).as_posix(): digest(p)
        for p in directory.rglob("*")
        if p.is_file() and p != manifest
    }
    recorded = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        if name in recorded:
            raise ValueError(f"Duplicate manifest entry: {name}")
        recorded[name] = checksum
    if not actual or recorded != actual:
        raise ValueError("Report manifest mismatch (missing, added or modified files)")
    return len(actual)


def verify_reports(directory):
    count = verify_manifest(directory)
    accuracy = directory / "accuracy"
    performance = directory / "performance"
    ap = json.loads((accuracy / "provenance.json").read_text())
    pp = json.loads((performance / "provenance.json").read_text())
    if ap["source_commit"] != pp["source_commit"]:
        raise ValueError("Experiment source commits differ")
    if (
        ap["lock_sha256"] != digest(ROOT / "uv.lock")
        or pp["lock_sha256"] != ap["lock_sha256"]
    ):
        raise ValueError("Archived lockfile checksum mismatch")
    if ap["original_sha256"] != digest(ROOT / "examples/sample_kpis.csv"):
        raise ValueError("Original dataset checksum mismatch")
    if ap["challenge_sha256"] != digest(accuracy / "challenge.csv"):
        raise ValueError("Challenge dataset checksum mismatch")
    if digest(accuracy / "forecast_config.json") != digest(
        ROOT / "examples/config.json"
    ):
        raise ValueError("Forecast configuration checksum mismatch")
    actual_accuracy = {
        p.relative_to(accuracy).as_posix(): digest(p)
        for p in accuracy.rglob("*")
        if p.is_file() and p.name != "provenance.json"
    }
    if ap["files"] != actual_accuracy:
        raise ValueError("Accuracy provenance checksum mismatch")
    for name in ("original", "challenge"):
        metrics, _ = read_evaluation(accuracy / name)
        print(
            f"{name}: {metrics['folds_scored']} folds; {metrics['common_scored_targets']} common targets; metrics verified"
        )
    measurements = pd.read_csv(performance / "measurements.csv")
    expected = {(2, 1), (2, 2), (24, 1), (24, 2), (24, 4)}
    if (
        set(zip(measurements["series_count"], measurements["workers"], strict=True))
        != expected
    ):
        raise ValueError("Unexpected performance workload configurations")
    if (
        not np.isfinite(measurements["seconds"]).all()
        or not (measurements["seconds"] > 0).all()
    ):
        raise ValueError("Invalid performance times")
    if (
        not (measurements["successful_series"] == measurements["series_count"]).all()
        or not (
            measurements["forecast_rows"] == measurements["series_count"] * 24
        ).all()
    ):
        raise ValueError("Incomplete benchmark forecasts")
    for _, group in measurements.groupby(["series_count", "workers"]):
        if sorted(group["repeat"]) != list(range(1, pp["repeats"] + 1)):
            raise ValueError("Invalid measured repetitions")
    summary = pd.read_csv(performance / "summary.csv")
    pd.testing.assert_frame_equal(
        summary, summarize(measurements), check_exact=False, rtol=1e-10, atol=1e-10
    )
    for series_count in (2, 24):
        workload = performance / f"series_{series_count}"
        if digest(workload / "input.csv") != pp["input_sha256"][str(series_count)]:
            raise ValueError("Performance input checksum mismatch")
        reference = pd.read_csv(workload / "forecast_1.csv")
        for workers in (w for n, w in sorted(expected) if n == series_count):
            cfg = json.loads((workload / f"config_{workers}.json").read_text())
            if cfg["workers"] != workers or cfg["random_seed"] != pp["forecast_seed"]:
                raise ValueError("Performance configuration mismatch")
            validate_forecast(
                pd.read_csv(workload / f"forecast_{workers}.csv"),
                series_count,
                reference,
            )
    print(
        f"Performance: {len(measurements)} measured runs; medians and archived forecasts verified"
    )
    print(f"Evidence verified: {count} files; source commit {ap['source_commit']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "reports")
    verify_reports(parser.parse_args().directory)


if __name__ == "__main__":
    main()
