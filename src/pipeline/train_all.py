"""Train every model, test them, and promote them only if they are good enough."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from src.models import train_anomaly, train_classifier, train_forecast
from src.models.evaluate import evaluate
from src.models.features import (
    KPIS,
    TARGET,
    add_features,
    learn_tables,
    load_readings,
    split_by_time,
)
from src.models.predictor import MODEL_PATH, Predictor

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
REGISTERED_NAME = "noc-fault-classifier"


def build_bundle(data):
    raw_train, _, _ = split_by_time(data)
    tables = learn_tables(raw_train)
    train, validation, test = split_by_time(add_features(data, tables))

    classifier = train_classifier.train(train, validation)
    detector = train_anomaly.train(train, validation)
    forecaster = train_forecast.train(train, validation, test, tables)
    return {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "tables": tables,
        "classifier": classifier,
        "detector": detector,
        "forecaster": forecaster,
        # Kept so that drift checks can compare new data with the training data.
        "reference": train.loc[train[TARGET] == "normal", KPIS].quantile(
            [i / 10 for i in range(1, 10)]),
    }


def score_period(predictor, data, period):
    """Score with full history, then keep only the rows of the period."""
    scored = predictor.score(data)
    return evaluate(period, scored[scored["time"].isin(period["time"].unique())])


def better_than_current(candidate_f1, data, validation):
    """The model in use must be beaten, or at least matched, on the same recent data."""
    if not MODEL_PATH.exists():
        return True, None
    current, _ = score_period(Predictor.load(), data, validation)
    return candidate_f1 >= current["macro_f1"] - 0.005, current["macro_f1"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="replace the current model anyway")
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    data = load_readings()
    _, validation, test = split_by_time(data)
    print(f"Training on {len(data)} readings from {data['tower_id'].nunique()} towers")

    bundle = build_bundle(data)
    predictor = Predictor(bundle)
    candidate, _ = score_period(predictor, data, validation)
    promote, current_f1 = better_than_current(candidate["macro_f1"], data, validation)
    results, matrix = score_period(predictor, data, test)

    print(f"\nChosen classifier: {bundle['classifier']['name']}")
    print("\nTest results per reading")
    print(pd.DataFrame(results["per_fault"]).T.to_string())
    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print(matrix.to_string())
    alerts = results["alerts"]
    print(f"\nAlerts on the test period: caught {alerts['caught_share']:.0%} of "
          f"{alerts['episodes']} faults, median delay {alerts['median_delay_min']:.0f} min, "
          f"{alerts['false_alarms_per_tower_week']:.2f} false alarms per tower per week")

    bundle["metrics"] = results
    mlflow.set_experiment("release")
    with mlflow.start_run(run_name=bundle["version"]):
        mlflow.log_params({"classifier": bundle["classifier"]["name"],
                           "forecaster": bundle["forecaster"]["method"],
                           "rows": len(data), "promoted": promote or args.force})
        mlflow.log_metrics({"validation_macro_f1": candidate["macro_f1"],
                            "test_macro_f1": results["macro_f1"],
                            "test_caught_share": alerts["caught_share"],
                            "test_false_alarms_per_tower_week":
                                alerts["false_alarms_per_tower_week"]})
        if promote or args.force:
            info = mlflow.sklearn.log_model(
                bundle["classifier"]["model"], name="classifier",
                serialization_format="cloudpickle", registered_model_name=REGISTERED_NAME)
            MlflowClient().set_registered_model_alias(
                REGISTERED_NAME, "champion", info.registered_model_version)

    if not (promote or args.force):
        print(f"\nNOT promoted: validation F1 {candidate['macro_f1']:.3f} is below "
              f"the current model's {current_f1:.3f}. The current model stays in use.")
        return

    MODEL_PATH.parent.mkdir(exist_ok=True)
    temporary = MODEL_PATH.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(MODEL_PATH)  # swap in one step, so the API never reads half a file
    Path("models/metrics.json").write_text(json.dumps(
        {"version": bundle["version"], "classifier": bundle["classifier"]["name"],
         "forecast": {"method": bundle["forecaster"]["method"],
                      "errors": bundle["forecaster"]["errors"]}, "test": results}, indent=2))
    print(f"\nPromoted version {bundle['version']} to {MODEL_PATH}")


if __name__ == "__main__":
    main()
