"""Data for the 3D map: the past day, and a what-if fault that never touches the database."""
from datetime import timedelta

import numpy as np

from src.models.features import KPIS
from src.models.predictor import confirmed
from src.monitoring.live import ACTIONS, WINDOW, describe, readings, usual_values
from src.simulator.faults import apply_fault

READING = timedelta(minutes=15)
FAULT_READINGS = 12     # a what-if fault lasts 3 hours
HEALTHY_READINGS = 3    # shown before it starts
BUILD_UP = 5            # readings until it reaches full strength


def frames(predictor, data, first_time):
    """The verdict and readings of every tower at every moment, as short lists."""
    scored = predictor.score(data)
    scored["confirmed"] = confirmed(scored)
    data = scored.merge(data, on=["time", "tower_id"])
    data = data[data["time"] >= first_time].sort_values(["tower_id", "time"])
    towers = {}
    for tower_id, rows in data.groupby("tower_id"):
        towers[tower_id] = {
            "verdict": rows["verdict"].tolist(),
            "confidence": rows["confidence"].astype(float).round(2).tolist(),
            "confirmed": rows["confirmed"].tolist(),
            "forecast": rows["forecast_load_1h"].astype(float).round(1).tolist(),
            "evidence": ["" if row["verdict"] == "normal" else
                         describe(row, usual_values(predictor, row), predictor.spread)
                         for _, row in rows.iterrows()],
            **{kpi: rows[kpi].astype(float).round(2).tolist() for kpi in KPIS},
        }
    return {"times": sorted(data["time"].unique()), "towers": towers, "actions": ACTIONS}


def timeline(predictor, hours, at=None):
    data = readings(at, timedelta(hours=hours) + WINDOW)
    if data.empty:
        return None
    return frames(predictor, data, data["time"].max() - timedelta(hours=hours) + READING)


def what_if(predictor, tower_id, fault, severity, at=None):
    """Damage a copy of the newest readings and let the real models judge it."""
    shown = HEALTHY_READINGS + FAULT_READINGS
    data = readings(at, READING * shown + WINDOW, tower_id)
    if len(data) < shown:
        return None
    data = data.astype({"load_pct": float, "active_users": float})
    rows = data.index[-FAULT_READINGS:]
    strength = severity * np.minimum(1, np.arange(1, FAULT_READINGS + 1) / BUILD_UP)
    apply_fault(data, rows, fault, strength)
    result = frames(predictor, data, data["time"].iloc[-shown])
    return {**result, "fault_starts_at": HEALTHY_READINGS}
