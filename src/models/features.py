"""Feature code shared by training and by the live system.

Using the same functions in both places means a model never sees a feature
calculated differently from the way it was during training.
"""
import numpy as np
import pandas as pd

from src.db.connection import read_frame

KPIS = ["load_pct", "active_users", "throughput_mbps",
        "latency_ms", "call_drop_rate_pct", "sinr_db"]
QUALITY_KPIS = ["throughput_mbps", "latency_ms", "call_drop_rate_pct", "sinr_db"]
TARGET = "fault_type"
LOAD_BINS = np.arange(0, 101, 5)

HISTORY = [f"{k}_{s}" for k in KPIS for s in ("avg_1h", "change_1h")]
VS_USUAL = [f"{k}_vs_usual" for k in KPIS]
VS_LOAD = [f"{k}_{s}" for k in QUALITY_KPIS for s in ("vs_load", "vs_load_1h")]


def load_readings():
    return read_frame(
        f"SELECT time, tower_id, {', '.join(KPIS)}, {TARGET} "
        "FROM kpi_readings ORDER BY tower_id, time")


def split_by_time(data):
    """Oldest 70% trains, the next 15% compares models, the newest 15% tests."""
    start, end = data["time"].min(), data["time"].max()
    validation_start = start + (end - start) * 0.70
    test_start = start + (end - start) * 0.85
    train = data[data["time"] < validation_start]
    validation = data[(data["time"] >= validation_start) & (data["time"] < test_start)]
    return train, validation, data[data["time"] >= test_start]


def time_keys(data):
    return [data["tower_id"], data["time"].dt.day_of_week >= 5, data["time"].dt.hour]


def learn_tables(train):
    """Learn what is typical. Uses healthy training rows only."""
    healthy = train[train[TARGET] == "normal"]
    usual = healthy.groupby(time_keys(healthy))[KPIS].median()
    usual.index.names = ["tower_id", "weekend", "hour"]

    # How far healthy readings normally move away from usual.
    keys = pd.MultiIndex.from_arrays(time_keys(healthy))
    spread = pd.Series((healthy[KPIS].to_numpy() - usual.reindex(keys).to_numpy()).std(axis=0),
                       index=KPIS)

    # Typical quality at each load level: a busy tower is expected to be slower.
    load_bin = np.digitize(healthy["load_pct"], LOAD_BINS)
    by_load = healthy.groupby(load_bin)[QUALITY_KPIS].median()
    by_load = by_load.reindex(range(1, len(LOAD_BINS) + 1)).interpolate().ffill().bfill()
    return {"usual": usual, "spread": spread, "by_load": by_load}


def add_features(data, tables):
    data = data.sort_values(["tower_id", "time"]).reset_index(drop=True)
    towers = data["tower_id"]

    def average_1h(column):
        rolled = data.groupby(towers, sort=False)[column].rolling(4, min_periods=1).mean()
        return rolled.reset_index(level=0, drop=True)

    for kpi in KPIS:
        data[f"{kpi}_avg_1h"] = average_1h(kpi)
        hour_ago = data.groupby(towers)[kpi].shift(4)
        data[f"{kpi}_change_1h"] = (data[kpi] - hour_ago).fillna(0)

    # Is this normal for this tower at this hour?
    usual = tables["usual"].reindex(pd.MultiIndex.from_arrays(time_keys(data)))
    for kpi in KPIS:
        data[f"{kpi}_vs_usual"] = data[kpi].to_numpy() - usual[kpi].to_numpy()

    # Is quality worse than this amount of traffic explains?
    expected = tables["by_load"].reindex(np.digitize(data["load_pct"], LOAD_BINS))
    for kpi in QUALITY_KPIS:
        data[f"{kpi}_vs_load"] = data[kpi].to_numpy() - expected[kpi].to_numpy()
        data[f"{kpi}_vs_load_1h"] = average_1h(f"{kpi}_vs_load")
    return data
