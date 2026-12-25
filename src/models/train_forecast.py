"""Forecast each tower's load one hour ahead."""
from pathlib import Path

import joblib
import mlflow
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from train_classifier import load_data, split_by_time

STEPS_AHEAD = 4  # 4 readings x 15 minutes = 1 hour


def make_dataset(data):
    """One row per forecast: what we know now, and the load one hour later."""
    data = data.sort_values(["tower_id", "time"]).copy()
    load = data.groupby("tower_id")["load_pct"]

    data["load_now"] = data["load_pct"]
    for lag in [1, 2, 4]:
        data[f"load_lag_{lag}"] = load.shift(lag)
    data["load_yesterday"] = load.shift(96 - STEPS_AHEAD)  # same time as the target
    data["target"] = load.shift(-STEPS_AHEAD)

    # From here on, 'time' means the moment we are forecasting.
    data["time"] = data["time"] + STEPS_AHEAD * np.timedelta64(15, "m")
    hour = data["time"].dt.hour + data["time"].dt.minute / 60
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["tower_number"] = data["tower_id"].str[-3:].astype(int)
    return data.dropna()


FEATURES = ["load_now", "load_lag_1", "load_lag_2", "load_lag_4",
            "load_yesterday", "hour_sin", "hour_cos", "tower_number"]


def main():
    data = make_dataset(load_data())
    train, validation, test = split_by_time(data)

    # Median load per tower and time of day, learned from training data.
    usual = train.groupby(["tower_id", train["time"].dt.time])["target"].median()

    def usual_load(part):
        return [usual[(t, c)] for t, c in zip(part["tower_id"], part["time"].dt.time)]

    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=300,
        min_samples_leaf=50, random_state=42)
    model.fit(train[FEATURES], train["target"])

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("traffic-forecasting")

    print("Average error in load percentage points (lower is better)")
    errors = {}
    for part_name, part in [("validation", validation), ("test", test)]:
        forecasts = {
            "same_as_now": part["load_now"],
            "usual_for_this_time": usual_load(part),
            "gradient_boosting": model.predict(part[FEATURES]),
        }
        print(f"\n{part_name}")
        for name, forecast in forecasts.items():
            error = mean_absolute_error(part["target"], forecast)
            print(f"  {name:22} {error:.2f}")
            errors[(part_name, name)] = error
            with mlflow.start_run(run_name=f"{name}_{part_name}"):
                mlflow.log_metric("mae", error)

    Path("models").mkdir(exist_ok=True)
    # Keep whichever method did best on validation, even if it is the simple one.
    best = min(["same_as_now", "usual_for_this_time", "gradient_boosting"],
               key=lambda n: errors[("validation", n)])
    joblib.dump({"method": best, "model": model, "usual": usual, "features": FEATURES},
                "models/load_forecaster.joblib")
    print(f"\nBest method: {best}")
    print("Saved forecaster to models/load_forecaster.joblib")


if __name__ == "__main__":
    main()