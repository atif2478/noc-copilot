"""Train a model that names the fault (or 'normal') for each KPI reading."""
import os
from pathlib import Path

import joblib
import pandas as pd
import psycopg
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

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


def main():
    data = load_data()

    # Learn from the past, test on the future: the last 8 days are held back.
    cutoff = data["time"].max() - pd.Timedelta(days=8)
    train = data[data["time"] <= cutoff]
    test = data[data["time"] > cutoff]
    print(f"Train rows: {len(train)}, test rows: {len(test)}")

    baseline = (test[TARGET] == "normal").mean()
    print(f"Accuracy if we always say 'normal': {baseline:.3f}")

    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=42
    )
    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])

    print("\nClassification report")
    print(classification_report(test[TARGET], predictions, digits=3))

    labels = list(model.classes_)
    matrix = confusion_matrix(test[TARGET], predictions, labels=labels)
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(pd.DataFrame(matrix, index=labels, columns=labels))

    print("\nFeature importance")
    importance = pd.Series(model.feature_importances_, index=FEATURES)
    print(importance.sort_values(ascending=False).round(3))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/fault_classifier.joblib")
    print("\nSaved model to models/fault_classifier.joblib")


if __name__ == "__main__":
    main()