"""Has the live data moved away from what the models were trained on?"""
import json
import sys
from datetime import timedelta

import numpy as np

from src.models.features import KPIS
from src.models.predictor import Predictor
from src.monitoring.live import readings

WINDOW = timedelta(days=7)  # whole weeks, so weekdays and weekends stay balanced
LIMIT = 0.2                 # a common rule of thumb for a significant change


def psi(edges, current):
    """Population Stability Index: 0 means unchanged, above 0.2 is a clear shift."""
    counts = np.bincount(np.digitize(current, edges), minlength=len(edges) + 1)
    actual = np.clip(counts / counts.sum(), 1e-4, None)
    expected = 1 / (len(edges) + 1)  # the edges are deciles, so each bin held 10%
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def check_drift(predictor):
    recent = readings(window=WINDOW)
    reference = predictor.bundle["reference"]
    scores = {kpi: round(psi(reference[kpi].to_numpy(), recent[kpi]), 3) for kpi in KPIS}
    return {"model_version": predictor.version, "readings": len(recent),
            "psi": scores, "limit": LIMIT, "drifted": [k for k in KPIS if scores[k] > LIMIT]}


if __name__ == "__main__":
    report = check_drift(Predictor.load())
    print(json.dumps(report, indent=2))
    sys.exit(1 if report["drifted"] else 0)
