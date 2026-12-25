"""Generate healthy KPI data for a few cell towers."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TOWERS = ["TWR001", "TWR002", "TWR003", "TWR004", "TWR005"]
DAYS = 30
FREQ = "15min"


def simulate_tower(tower_id, times, rng):
    hour = (times.hour + times.minute / 60).to_numpy()

    # The daily wave is lowest at 2 am and highest at 2 pm,
    # with an extra evening bump around 8 pm.
    daily = 0.45 + 0.25 * np.sin((hour - 8) * np.pi / 12)
    evening = 0.20 * np.exp(-((hour - 20) ** 2) / 4)
    tower_size = rng.uniform(0.8, 1.2)
    load = (daily + evening) * tower_size + rng.normal(0, 0.03, len(times))
    load = np.clip(load, 0.05, 0.95)

    users = rng.poisson(load * 200)
    throughput = np.clip(60 * (1 - 0.7 * load) + rng.normal(0, 2, len(times)), 1, None)
    latency = 20 + 30 * load**2 + rng.normal(0, 1.5, len(times))
    drop_rate = np.clip(0.3 + 0.8 * load**3 + rng.normal(0, 0.05, len(times)), 0, None)

    return pd.DataFrame({
        "timestamp": times,
        "tower_id": tower_id,
        "load_pct": (load * 100).round(1),
        "active_users": users,
        "throughput_mbps": throughput.round(2),
        "latency_ms": latency.round(2),
        "call_drop_rate_pct": drop_rate.round(3),
    })


def main():
    rng = np.random.default_rng(SEED)
    times = pd.date_range("2026-01-01", periods=DAYS * 96, freq=FREQ)
    data = pd.concat([simulate_tower(t, times, rng) for t in TOWERS], ignore_index=True)

    output = Path("data/raw/kpis.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    print(f"Saved {len(data)} rows to {output}")
    print(data.head())


if __name__ == "__main__":
    main()