"""Generate KPI data with labelled faults for ten cell towers.

history.csv is what the models learn from. live.csv is kept back and is
replayed later as if it were arriving from the network.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulator.faults import inject_faults

SEED = 42
START = "2026-06-01"
READINGS_PER_DAY = 96
# Office areas are quiet at weekends, home areas are busier.
TOWERS = {f"TWR{i:03d}": "office" if i % 2 else "home" for i in range(1, 11)}


def slow_noise(size, rng, spread=0.05, memory=0.98):
    """Demand that drifts up and down over hours, instead of jumping each reading."""
    shocks = rng.normal(0, spread * np.sqrt(1 - memory**2), size)
    values = np.empty(size)
    values[0] = rng.normal(0, spread)
    for i in range(1, size):
        values[i] = memory * values[i - 1] + shocks[i]
    return values


def simulate_tower(tower_id, area, times, rng):
    size = len(times)
    hour = (times.hour + times.minute / 60).to_numpy()
    weekend = (times.day_of_week >= 5).astype(float)

    # The daily wave is lowest at 2 am and highest at 2 pm,
    # with an extra evening bump around 8 pm.
    daily = 0.42 + 0.22 * np.sin((hour - 8) * np.pi / 12)
    evening = 0.18 * np.exp(-((hour - 20) ** 2) / 4)
    weekend_effect = 1 + weekend * (-0.25 if area == "office" else 0.12)
    growth = 1 + 0.10 * np.arange(size) / (180 * READINGS_PER_DAY)
    tower_size = rng.uniform(0.8, 1.15)

    load = (daily + evening) * weekend_effect * growth * tower_size
    load = load + slow_noise(size, rng) + rng.normal(0, 0.02, size)
    load = np.clip(load, 0.05, 0.95)

    return pd.DataFrame({
        "timestamp": times,
        "tower_id": tower_id,
        "load_pct": load * 100,
        "active_users": rng.poisson(load * 200),
        "throughput_mbps": np.clip(60 * (1 - 0.7 * load) + rng.normal(0, 2, size), 1, None),
        "latency_ms": 20 + 30 * load**2 + rng.normal(0, 1.5, size),
        "call_drop_rate_pct": np.clip(0.3 + 0.8 * load**3 + rng.normal(0, 0.05, size), 0, None),
        "sinr_db": 18 - 6 * load + rng.normal(0, 1, size),
    })


def generate(days, live_days=0, seed=SEED):
    rng = np.random.default_rng(seed)
    times = pd.date_range(START, periods=(days + live_days) * READINGS_PER_DAY,
                          freq="15min", tz="UTC")
    towers = [inject_faults(simulate_tower(tower, area, times, rng), rng)
              for tower, area in TOWERS.items()]
    data = pd.concat(towers, ignore_index=True)
    cutoff = times[0] + pd.Timedelta(days=days)
    return data[data["timestamp"] < cutoff], data[data["timestamp"] >= cutoff]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--live-days", type=int, default=14)
    args = parser.parse_args()

    history, live = generate(args.days, args.live_days)
    folder = Path("data/raw")
    folder.mkdir(parents=True, exist_ok=True)
    history.to_csv(folder / "history.csv", index=False)
    live.to_csv(folder / "live.csv", index=False)
    print(f"Saved {len(history)} history rows and {len(live)} live rows to {folder}")
    print(history["fault_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
