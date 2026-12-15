"""Generate a fixed, synthetic characterization scenario (not customer data)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_SEED = 20261215
DAYS = 42


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(DATA_SEED)
    index = np.arange(DAYS * 24)
    timestamps = pd.date_range("2026-03-01", periods=len(index), freq="1h")
    daily = np.sin(2 * np.pi * index / 24)
    weekly = np.cos(2 * np.pi * index / 168)
    specs = [
        ("seasonal", 100 + 12 * daily + 7 * weekly, 4),
        ("trend", 65 + 0.045 * index + 10 * daily + 4 * weekly, 5),
        ("level_shift", 120 + 9 * daily + 6 * weekly + 28 * (index >= 28 * 24), 6),
        ("noisy_gaps", 200 + 16 * daily + 8 * weekly, 14),
    ]
    frames = []
    for name, signal, noise in specs:
        values = np.maximum(0, signal + rng.normal(0, noise, len(index))).round(2)
        keep = np.ones(len(index), dtype=bool)
        if name == "noisy_gaps":
            keep = rng.random(len(index)) >= 0.04
            keep[25 * 24 + 6 : 25 * 24 + 18] = False
            keep[[0, -1]] = True
        frames.append(
            pd.DataFrame(
                {
                    "region": name,
                    "metric": "request_count",
                    "timestamp": timestamps[keep],
                    "value": values[keep],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(args.output, index=False)
    print(f"Wrote synthetic scenario (seed {DATA_SEED}) to {args.output}")


if __name__ == "__main__":
    main()
