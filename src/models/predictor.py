"""Turns raw readings into a verdict. Used by evaluation, the API and the live monitor."""
from pathlib import Path

import joblib
import pandas as pd

from src.models.features import add_features
from src.models.train_forecast import forecast_features, predict

MODEL_PATH = Path("models/noc_models.joblib")
# A fault must show in two readings in a row before anyone is alerted.
READINGS_TO_CONFIRM = 2


class Predictor:
    def __init__(self, bundle):
        self.bundle = bundle
        self.version = bundle["version"]
        self.spread = bundle["tables"]["spread"]

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(joblib.load(path))

    def score(self, readings):
        """Return one row per reading with the verdict, confidence and forecast."""
        bundle = self.bundle
        data = add_features(readings, bundle["tables"])

        classifier = bundle["classifier"]
        probabilities = classifier["model"].predict_proba(data[classifier["features"]])
        labels = classifier["model"].classes_[probabilities.argmax(axis=1)]

        detector = bundle["detector"]
        strangeness = -detector["model"].score_samples(data[detector["features"]])

        result = data[["time", "tower_id"]].copy()
        result["label"] = labels
        result["confidence"] = probabilities.max(axis=1)
        result["unusual"] = strangeness > detector["threshold"]
        result["verdict"] = result["label"]
        unexplained = (result["label"] == "normal") & result["unusual"]
        result.loc[unexplained, "verdict"] = "unknown_issue"

        inputs = forecast_features(data, bundle["tables"])
        forecaster = bundle["forecaster"]
        result["forecast_load_1h"] = predict(forecaster["method"], forecaster["model"], inputs)
        return result


def confirmed(scored):
    """True where the last READINGS_TO_CONFIRM verdicts of a tower all show a problem."""
    problem = (scored["verdict"] != "normal").astype(int)
    count = problem.groupby(scored["tower_id"]).rolling(READINGS_TO_CONFIRM).sum()
    return pd.Series(count.reset_index(level=0, drop=True) == READINGS_TO_CONFIRM,
                     index=scored.index)
