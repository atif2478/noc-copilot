"""Anomaly detector that learns only what healthy towers look like."""
import mlflow
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support

from src.models.features import KPIS, TARGET, VS_LOAD, VS_USUAL

FEATURES = KPIS + VS_USUAL + VS_LOAD
# Share of healthy training readings we accept as false alarms.
ALARM_RATES = [0.002, 0.005, 0.01, 0.02]


def evaluate(detector, data):
    flagged = -detector["model"].score_samples(data[FEATURES]) > detector["threshold"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        data[TARGET] != "normal", flagged, average="binary", zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1}


def train(train_data, validation):
    mlflow.set_experiment("anomaly-detection")
    healthy = train_data.loc[train_data[TARGET] == "normal", FEATURES]
    model = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(healthy)
    # score_samples is higher for normal rows, so flip it: higher = stranger.
    healthy_scores = -model.score_samples(healthy)

    print("\nAnomaly detector (validation)")
    results = []
    for rate in ALARM_RATES:
        detector = {"model": model, "features": FEATURES,
                    "threshold": float(np.quantile(healthy_scores, 1 - rate))}
        metrics = evaluate(detector, validation)
        with mlflow.start_run(run_name=f"alarm_rate_{rate}"):
            mlflow.log_param("alarm_rate", rate)
            mlflow.log_metrics({f"validation_{k}": v for k, v in metrics.items()})
        print(f"  alarm rate {rate:<6} precision {metrics['precision']:.3f} "
              f"recall {metrics['recall']:.3f} F1 {metrics['f1']:.3f}")
        results.append((metrics["f1"], detector))
    return max(results, key=lambda r: r[0])[1]
