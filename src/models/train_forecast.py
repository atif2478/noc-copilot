"""Forecast each tower's load one hour ahead."""
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

STEPS_AHEAD = 4  # 4 readings x 15 minutes = 1 hour
FEATURES = ["load_now", "load_avg_1h", "load_change_1h", "usual_now", "usual_then",
            "hour", "weekend"]


def usual_load(tables, tower_ids, times):
    keys = pd.MultiIndex.from_arrays([tower_ids, times.dt.day_of_week >= 5, times.dt.hour])
    return tables["usual"]["load_pct"].reindex(keys).to_numpy()


def forecast_features(data, tables):
    """What we know now. Expects rows that already went through add_features."""
    target_time = data["time"] + pd.Timedelta(minutes=15 * STEPS_AHEAD)
    return pd.DataFrame({
        "load_now": data["load_pct"],
        "load_avg_1h": data["load_pct_avg_1h"],
        "load_change_1h": data["load_pct_change_1h"],
        "usual_now": usual_load(tables, data["tower_id"], data["time"]),
        "usual_then": usual_load(tables, data["tower_id"], target_time),
        "hour": target_time.dt.hour + target_time.dt.minute / 60,
        "weekend": (target_time.dt.day_of_week >= 5).astype(int),
    }, index=data.index)


def predict(method, model, inputs):
    if method == "same_as_now":
        return inputs["load_now"].to_numpy()
    if method == "usual_for_this_time":
        return inputs["usual_then"].to_numpy()
    return np.clip(model.predict(inputs[FEATURES]), 0, 100)


def with_target(data, tables):
    target = data.groupby("tower_id")["load_pct"].shift(-STEPS_AHEAD)
    known = target.notna()
    return forecast_features(data[known], tables), target[known]


def train(train_data, validation, test, tables):
    mlflow.set_experiment("traffic-forecasting")
    inputs, target = with_target(train_data, tables)
    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05,
                                          max_iter=300, min_samples_leaf=50, random_state=42)
    model.fit(inputs[FEATURES], target)

    print("\nLoad forecast, average error in load points (validation / test)")
    errors = {}
    for method in ["same_as_now", "usual_for_this_time", "gradient_boosting"]:
        scores = {}
        for part_name, part in [("validation", validation), ("test", test)]:
            part_inputs, part_target = with_target(part, tables)
            scores[part_name] = mean_absolute_error(
                part_target, predict(method, model, part_inputs))
        with mlflow.start_run(run_name=method):
            mlflow.log_metrics({f"{k}_mae": v for k, v in scores.items()})
        print(f"  {method:22} {scores['validation']:.2f} / {scores['test']:.2f}")
        errors[method] = scores

    best = min(errors, key=lambda m: errors[m]["validation"])
    return {"method": best, "model": model, "errors": errors}
