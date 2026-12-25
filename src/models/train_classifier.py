"""Train fault classifiers, track them in MLflow and save the best one."""
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import psycopg
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

FEATURES = ["load_pct", "active_users", "throughput_mbps",
            "latency_ms", "call_drop_rate_pct", "sinr_db"]
TARGET = "fault_type"


def load_data():
    load_dotenv()
    with psycopg.connect(
        host="127.0.0.1",
        port=5433,
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        dbname=os.environ["DB_NAME"],
    ) as conn:
        columns = ["time", "tower_id"] + FEATURES + [TARGET]
        rows = conn.execute(
            f"SELECT {', '.join(columns)} FROM kpi_readings ORDER BY time, tower_id"
        ).fetchall()
    return pd.DataFrame(rows, columns=columns)


def add_history(data):
    """Add what each tower looked like over the previous hour."""
    data = data.sort_values(["tower_id", "time"]).copy()
    new_columns = []
    for column in FEATURES:
        per_tower = data.groupby("tower_id")[column]
        data[f"{column}_avg_1h"] = per_tower.transform(lambda x: x.rolling(4, min_periods=1).mean())
        data[f"{column}_change_1h"] = data[column] - per_tower.shift(4).fillna(data[column])
        new_columns += [f"{column}_avg_1h", f"{column}_change_1h"]
    return data, FEATURES + new_columns


def add_usual(data, features):
    """Compare each reading with what is usual for that tower at that hour."""
    train, _, _ = split_by_time(data)
    # Learned from training data only, so nothing leaks in from the future.
    usual = train.groupby(["tower_id", train["time"].dt.hour])[FEATURES].median()
    keys = pd.MultiIndex.from_arrays([data["tower_id"], data["time"].dt.hour])
    expected = usual.reindex(keys)

    data = data.copy()
    new_columns = []
    for column in FEATURES:
        data[f"{column}_vs_usual"] = data[column].to_numpy() - expected[column].to_numpy()
        new_columns.append(f"{column}_vs_usual")
    return data, features + new_columns


def split_by_time(data):
    """Oldest data trains, the next 6 days compare models, the last 6 days test."""
    end = data["time"].max()
    validation_start = end - pd.Timedelta(days=12)
    test_start = end - pd.Timedelta(days=6)
    train = data[data["time"] <= validation_start]
    validation = data[(data["time"] > validation_start) & (data["time"] <= test_start)]
    test = data[data["time"] > test_start]
    return train, validation, test


def main():
    data, history_features = add_history(load_data())
    data, usual_features = add_usual(data, history_features)
    train, validation, test = split_by_time(data)
    print(f"Train: {len(train)}, validation: {len(validation)}, test: {len(test)}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fault-classification")

    experiments = {
        "current_reading_only": FEATURES,
        "with_1h_history": history_features,
        "history_and_usual": usual_features,
    }
    results = {}

    for name, features in experiments.items():
        with mlflow.start_run(run_name=name):
            params = {"n_estimators": 200, "min_samples_leaf": 5,
                      "class_weight": "balanced", "random_state": 42}
            model = RandomForestClassifier(**params)
            model.fit(train[features], train[TARGET])
            report = classification_report(
                validation[TARGET], model.predict(validation[features]),
                output_dict=True, zero_division=0)
            score = report["macro avg"]["f1-score"]

            mlflow.log_params(params)
            mlflow.log_param("feature_count", len(features))
            mlflow.log_metric("validation_macro_f1", score)
            for label in model.classes_:
                for metric in ["precision", "recall"]:
                    mlflow.log_metric(f"validation_{label}_{metric}", report[label][metric])
            results[name] = (score, model, features, mlflow.active_run().info.run_id)
            print(f"{name:22} macro F1: {score:.3f}  "
                  f"congestion precision: {report['congestion']['precision']:.3f}  "
                  f"recall: {report['congestion']['recall']:.3f}")

    best = max(results, key=lambda n: results[n][0])
    score, model, features, run_id = results[best]
    print(f"\nBest model: {best}")

    # The test data is used only once, for the model we already chose.
    predictions = model.predict(test[features])
    print(classification_report(test[TARGET], predictions, digits=3))
    labels = list(model.classes_)
    matrix = confusion_matrix(test[TARGET], predictions, labels=labels)
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(pd.DataFrame(matrix, index=labels, columns=labels))

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("test_macro_f1",
                          f1_score(test[TARGET], predictions, average="macro"))
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features}, "models/fault_classifier.joblib")
    print("\nSaved model to models/fault_classifier.joblib")


if __name__ == "__main__":
    main()