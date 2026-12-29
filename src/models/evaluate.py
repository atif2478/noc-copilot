"""Measure the whole system the way an engineer would experience it."""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.models.features import TARGET
from src.models.predictor import confirmed


def episode_metrics(truth, scored):
    """How many faults are caught, how fast, and how many false alarms are raised."""
    data = scored.merge(truth[["time", "tower_id", TARGET]], on=["time", "tower_id"])
    data = data.sort_values(["tower_id", "time"]).reset_index(drop=True)
    data["alert"] = confirmed(data)

    new_tower = data["tower_id"] != data["tower_id"].shift()
    data["episode"] = ((data[TARGET] != data[TARGET].shift()) | new_tower).cumsum()

    rows = []
    for _, part in data[data[TARGET] != "normal"].groupby("episode"):
        alerts = part[part["alert"]]
        delay = None if alerts.empty else (
            alerts["time"].iloc[0] - part["time"].iloc[0]).total_seconds() / 60
        rows.append({"fault": part[TARGET].iloc[0], "caught": not alerts.empty,
                     "delay_min": delay})
    episodes = pd.DataFrame(rows)

    # A false alarm is an alert that starts while the tower is healthy. Alerts that
    # simply continue from a fault that has just ended are not counted.
    starts = data["alert"] & (~data["alert"].shift(fill_value=False) | new_tower)
    false_alarms = int((starts & (data[TARGET] == "normal")).sum())
    weeks = (data["time"].max() - data["time"].min()).total_seconds() / 604800
    return {
        "episodes": len(episodes),
        "caught_share": float(episodes["caught"].mean()),
        "caught_by_fault": episodes.groupby("fault")["caught"].mean().round(3).to_dict(),
        "median_delay_min": float(episodes["delay_min"].median()),
        "false_alarms_per_tower_week": false_alarms / data["tower_id"].nunique() / weeks,
    }


def evaluate(truth, scored):
    merged = scored.merge(truth[["time", "tower_id", TARGET]], on=["time", "tower_id"])
    report = classification_report(merged[TARGET], merged["label"],
                                   output_dict=True, zero_division=0)
    labels = sorted(merged[TARGET].unique())
    matrix = pd.DataFrame(confusion_matrix(merged[TARGET], merged["label"], labels=labels),
                          index=labels, columns=labels)
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "per_fault": {k: {m: round(report[k][m], 3) for m in ("precision", "recall", "f1-score")}
                      for k in labels},
        "alerts": episode_metrics(truth, scored),
    }, matrix
