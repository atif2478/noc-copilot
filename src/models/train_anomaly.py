"""Train an anomaly detector that learns only what normal towers look like."""
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support

# Reuse the data loading and features from the classifier.
from train_classifier import TARGET, add_history, add_usual, load_data, split_by_time

# Share of normal training readings we accept as false alarms.
ALARM_RATES = [0.005, 0.01, 0.02, 0.05]


def evaluate(data, anomaly_scores, threshold):
    is_fault = data[TARGET] != "normal"
    flagged = anomaly_scores > threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        is_fault, flagged, average="binary", zero_division=0)
    return flagged, {"precision": precision, "recall": recall, "f1": f1}


def main():
    data, history_features = add_history(load_data())
    data, features = add_usual(data, history_features)
    train, validation, test = split_by_time(data)
    normal = train[train[TARGET] == "normal"]

    model = IsolationForest(n_estimators=200, random_state=42)
    model.fit(normal[features])

    # score_samples is higher for normal rows, so flip it: higher = stranger.
    normal_scores = -model.score_samples(normal[features])
    validation_scores = -model.score_samples(validation[features])

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("anomaly-detection")

    results = []
    for rate in ALARM_RATES:
        threshold = float(np.quantile(normal_scores, 1 - rate))
        _, metrics = evaluate(validation, validation_scores, threshold)
        with mlflow.start_run(run_name=f"alarm_rate_{rate}"):
            mlflow.log_param("alarm_rate", rate)
            mlflow.log_metrics({f"validation_{k}": v for k, v in metrics.items()})
        results.append((metrics["f1"], rate, threshold))
        print(f"alarm rate {rate:<6} precision: {metrics['precision']:.3f}  "
              f"recall: {metrics['recall']:.3f}  F1: {metrics['f1']:.3f}")

    _, rate, threshold = max(results)
    print(f"\nChosen alarm rate: {rate}")

    test_scores = -model.score_samples(test[features])
    flagged, metrics = evaluate(test, test_scores, threshold)
    print("Test  " + "  ".join(f"{k}: {v:.3f}" for k, v in metrics.items()))
    print("\nShare of each type that was flagged on the test data")
    print(pd.Series(flagged, index=test.index).groupby(test[TARGET]).mean().round(3).to_string())

    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features, "threshold": threshold},
                "models/anomaly_detector.joblib")
    print("\nSaved model to models/anomaly_detector.joblib")


if __name__ == "__main__":
    main()