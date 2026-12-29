"""Inject labelled faults and harmless busy events into healthy tower data."""
import numpy as np

FAULTS = ["congestion", "interference", "hardware_failure"]
DAYS_PER_EPISODE = 7.5  # each fault type hits a tower about 4 times a month
DAYS_PER_BUSY_EVENT = 5


def pick_window(data, used, rng):
    """Find a free stretch of 1 to 4 hours and mark it as used."""
    while True:
        length = int(rng.integers(4, 17))
        start = int(rng.integers(1, len(data) - length - 1))
        if not used[start - 1 : start + length + 1].any():
            used[start : start + length] = True
            return data.index[start : start + length]


def ramp(length, rng):
    """Strength of a fault over time: it builds up, up to a random maximum."""
    severity = rng.uniform(0.35, 1.0)
    build_up = int(rng.integers(2, 9))
    return severity * np.minimum(1, np.arange(1, length + 1) / build_up)


def move_towards(data, rows, column, target, strength):
    current = data.loc[rows, column]
    data.loc[rows, column] = current + strength * (target - current)


def apply_fault(data, rows, fault, s):
    """Change the readings the way this fault does. s is the strength over time, 0 to 1."""
    if fault == "congestion":
        move_towards(data, rows, "load_pct", 97, s)
        move_towards(data, rows, "active_users", 235, s)
        data.loc[rows, "throughput_mbps"] *= 1 - 0.55 * s
        data.loc[rows, "latency_ms"] *= 1 + 0.8 * s
        data.loc[rows, "call_drop_rate_pct"] *= 1 + 0.8 * s
    elif fault == "interference":
        data.loc[rows, "sinr_db"] -= 10 * s
        data.loc[rows, "throughput_mbps"] *= 1 - 0.5 * s
        data.loc[rows, "latency_ms"] *= 1 + 0.2 * s
        data.loc[rows, "call_drop_rate_pct"] *= 1 + 1.5 * s
    else:  # hardware_failure
        data.loc[rows, "load_pct"] *= 1 - 0.7 * s
        data.loc[rows, "active_users"] *= 1 - 0.85 * s
        data.loc[rows, "throughput_mbps"] *= 1 - 0.8 * s
        data.loc[rows, "latency_ms"] *= 1 + 0.5 * s
        data.loc[rows, "call_drop_rate_pct"] *= 1 + 4 * s


def inject_faults(data, rng):
    data = data.copy()
    data = data.astype({"load_pct": float, "active_users": float})
    data["fault_type"] = "normal"
    used = np.zeros(len(data), dtype=bool)
    days = len(data) / 96
    episodes_per_fault = max(1, round(days / DAYS_PER_EPISODE))
    busy_events = max(1, round(days / DAYS_PER_BUSY_EVENT))

    for fault in FAULTS * episodes_per_fault:
        rows = pick_window(data, used, rng)
        s = ramp(len(rows), rng)

        apply_fault(data, rows, fault, s)
        data.loc[rows, "fault_type"] = fault

    # Harmless crowds: busier and a bit slower, but nothing is broken.
    for _ in range(busy_events):
        rows = pick_window(data, used, rng)
        s = ramp(len(rows), rng) * 0.6
        move_towards(data, rows, "load_pct", 97, s)
        move_towards(data, rows, "active_users", 235, s)
        data.loc[rows, "throughput_mbps"] *= 1 - 0.3 * s
        data.loc[rows, "latency_ms"] *= 1 + 0.3 * s

    # Measurement noise on every reading.
    for column in ["throughput_mbps", "latency_ms", "call_drop_rate_pct"]:
        data[column] *= rng.normal(1, 0.08, len(data))
    data["sinr_db"] += rng.normal(0, 1.0, len(data))

    data["load_pct"] = data["load_pct"].clip(0, 100).round(1)
    data["active_users"] = data["active_users"].round().astype(int)
    columns = ["throughput_mbps", "latency_ms", "sinr_db"]
    data[columns] = data[columns].round(2)
    data["call_drop_rate_pct"] = data["call_drop_rate_pct"].round(3)
    return data