"""Compare the fine-tuned LLM with the Random Forest on the same test examples."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.finetune.build_dataset import FOLDER, READINGS
from src.models.features import KPIS, TARGET
from src.models.predictor import Predictor

RESULTS = Path("models/finetune_results.json")


def forest_scores(examples):
    test = pd.DataFrame([{"tower_id": e["tower_id"], "time": pd.Timestamp(e["time"])}
                         for e in examples])
    readings = pd.read_csv(READINGS, parse_dates=["timestamp"])
    readings = readings.rename(columns={"timestamp": "time"})
    # A day of history before the first test example is enough for every feature.
    recent = readings[readings["time"] >= test["time"].min() - pd.Timedelta(days=1)]
    scored = Predictor.load().score(recent[["time", "tower_id", *KPIS]])
    rows = test.merge(scored, on=["tower_id", "time"]).merge(
        readings[["tower_id", "time", TARGET]], on=["tower_id", "time"])
    assert len(rows) == len(test), "Some test examples were not found in the readings"
    return {"accuracy": accuracy_score(rows[TARGET], rows["label"]),
            "macro_f1": f1_score(rows[TARGET], rows["label"], average="macro")}


def main():
    if not (FOLDER / "test.jsonl").exists():
        raise SystemExit("Run this first: python -m src.finetune.build_dataset")
    lines = (FOLDER / "test.jsonl").read_text(encoding="utf-8").splitlines()
    examples = [json.loads(line) for line in lines]
    table = {"Random Forest": forest_scores(examples)}
    if RESULTS.exists():
        results = json.loads(RESULTS.read_text())
        name = results["base"].split("/")[-1]
        names = "".join(sorted(e["tower_id"] + e["time"] for e in examples))
        if results["test_fingerprint"] != hashlib.md5(names.encode()).hexdigest():
            raise SystemExit("The LLM was tested on other examples, so this is not a fair "
                             "comparison. Create the data again on both computers.")
        table = {f"{name}, original": results["before"],
                 f"{name}, fine-tuned": results["after"], **table}
    else:
        print(f"To add the LLM, save the file from Colab as {RESULTS}")
    print(f"\n{len(examples)} test examples, the same number per fault\n")
    print(pd.DataFrame(table).T.map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()
