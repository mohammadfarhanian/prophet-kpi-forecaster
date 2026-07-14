from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(7)
    timestamps = pd.date_range("2026-01-01", periods=24 * 28, freq="1h")
    rows = []

    for region, baseline in [("north", 120), ("south", 90)]:
        hour = timestamps.hour.to_numpy()
        day = timestamps.dayofweek.to_numpy()
        daily = 18 * np.sin(2 * np.pi * hour / 24)
        weekly = 8 * np.cos(2 * np.pi * day / 7)
        noise = rng.normal(0, 4, len(timestamps))

        values = baseline + daily + weekly + noise
        rows.append(
            pd.DataFrame(
                {
                    "region": region,
                    "metric": "request_count",
                    "timestamp": timestamps,
                    "value": values.round(2),
                }
            )
        )

    output = Path(__file__).with_name("sample_kpis.csv")
    pd.concat(rows, ignore_index=True).to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
