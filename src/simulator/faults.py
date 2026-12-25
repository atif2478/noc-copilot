"""Inject labelled faults into healthy tower data."""
import numpy as np

FAULTS = ["congestion", "interference", "hardware_failure"]
EPISODES_PER_FAULT = 4


def inject_faults(data, rng):
    data = data.copy()
    data["fault_type"] = "normal"

    for fault in FAULTS * EPISODES_PER_FAULT:
        length = rng.integers(4, 17)  # 4 to 16 readings = 1 to 4 hours

        # Pick a time window that does not overlap or touch another fault.
        while True:
            start = rng.integers(1, len(data) - length - 1)
            around = data["fault_type"].iloc[start - 1 : start + length + 1]
            if (around == "normal").all():
                break

        rows = data.index[start : start + length]

        if fault == "congestion":
            data.loc[rows, "load_pct"] = rng.uniform(90, 99, length).round(1)
            data.loc[rows, "active_users"] = rng.poisson(230, length)
            data.loc[rows, "throughput_mbps"] *= 0.45
            data.loc[rows, "latency_ms"] *= 1.8
            data.loc[rows, "call_drop_rate_pct"] *= 1.8
        elif fault == "interference":
            data.loc[rows, "sinr_db"] -= rng.uniform(8, 12, length)
            data.loc[rows, "throughput_mbps"] *= 0.5
            data.loc[rows, "latency_ms"] *= 1.2
            data.loc[rows, "call_drop_rate_pct"] *= 2.5
        else:  # hardware_failure
            data.loc[rows, "load_pct"] = (data.loc[rows, "load_pct"] * 0.3).round(1)
            data.loc[rows, "active_users"] = rng.poisson(15, length)
            data.loc[rows, "throughput_mbps"] *= 0.2
            data.loc[rows, "latency_ms"] *= 1.5
            data.loc[rows, "call_drop_rate_pct"] *= 5

        data.loc[rows, "fault_type"] = fault

    columns = ["throughput_mbps", "latency_ms", "sinr_db"]
    data[columns] = data[columns].round(2)
    data["call_drop_rate_pct"] = data["call_drop_rate_pct"].round(3)
    return data