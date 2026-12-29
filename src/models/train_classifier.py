"""Compare fault classifiers and return the best one."""
import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report

from src.models.features import HISTORY, KPIS, TARGET, VS_LOAD, VS_USUAL


def random_forest():
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
                                  class_weight="balanced_subsample",
                                  random_state=42, n_jobs=-1)


def boosting():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                          min_samples_leaf=40, random_state=42)


EXPERIMENTS = {
    "forest_current_reading": (random_forest, KPIS),
    "forest_history": (random_forest, KPIS + HISTORY),
    "forest_history_usual": (random_forest, KPIS + HISTORY + VS_USUAL),
    "forest_all": (random_forest, KPIS + HISTORY + VS_USUAL + VS_LOAD),
    "boosting_all": (boosting, KPIS + HISTORY + VS_USUAL + VS_LOAD),
}


def score(model, features, data):
    return classification_report(data[TARGET], model.predict(data[features]),
                                 output_dict=True, zero_division=0)


def train(train_data, validation):
    mlflow.set_experiment("fault-classification")
    results = {}
    print("\nFault classifier (validation)")
    for name, (make_model, features) in EXPERIMENTS.items():
        with mlflow.start_run(run_name=name):
            model = make_model().fit(train_data[features], train_data[TARGET])
            report = score(model, features, validation)
            macro_f1 = report["macro avg"]["f1-score"]

            mlflow.log_params({"model": type(model).__name__, "features": len(features)})
            mlflow.log_metric("validation_macro_f1", macro_f1)
            for label in model.classes_:
                for metric in ("precision", "recall"):
                    mlflow.log_metric(f"validation_{label}_{metric}", report[label][metric])

        results[name] = {"name": name, "model": model, "features": features,
                         "validation_macro_f1": macro_f1}
        congestion = report["congestion"]
        print(f"  {name:24} macro F1 {macro_f1:.3f}   congestion precision "
              f"{congestion['precision']:.3f} recall {congestion['recall']:.3f}")
    return max(results.values(), key=lambda r: r["validation_macro_f1"])
