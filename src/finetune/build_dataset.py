"""Turn labelled readings into question and answer pairs for fine-tuning.

The time split is the same as for the other models, so the test questions
come from days that no model has seen. The readings come from the simulator's
file, not from the database, so this also runs on Google Colab.
"""
import json
from pathlib import Path

import pandas as pd

from src.models.features import (
    KPIS,
    TARGET,
    add_features,
    learn_tables,
    split_by_time,
    time_keys,
)
from src.monitoring.live import ACTIONS, LABELS, describe

READINGS = Path("data/raw/history.csv")
FOLDER = Path("data/finetune")
PER_CLASS = {"train": 800, "validation": 100, "test": 100}
INSTRUCTION = ("You are a mobile network expert. Name the fault: normal, congestion, "
               "interference or hardware_failure. Then give the evidence and the action.")


def example(row, usual, spread):
    lines = [f"{LABELS[k]}: {row[k]:.1f} (usual {usual[k]:.1f}, last hour average "
             f"{row[f'{k}_avg_1h']:.1f})" for k in KPIS]
    fault = row[TARGET]
    evidence = describe(row, usual, spread)
    action = "No action is needed." if fault == "normal" else ACTIONS[fault]
    return {"tower_id": row["tower_id"], "time": row["time"].isoformat(), "messages": [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": "\n".join(lines)},
        {"role": "assistant",
         "content": f"Fault: {fault}\nEvidence: {evidence}.\nAction: {action}"}]}


def main():
    data = pd.read_csv(READINGS, parse_dates=["timestamp"]).rename(columns={"timestamp": "time"})
    tables = learn_tables(split_by_time(data)[0])
    data = add_features(data, tables)
    usual = tables["usual"].reindex(pd.MultiIndex.from_arrays(time_keys(data)))
    usual.index = data.index

    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, part in zip(PER_CLASS, split_by_time(data)):
        # The same number per fault, so the model cannot win by always saying normal.
        rows = pd.concat([group.sample(min(PER_CLASS[name], len(group)), random_state=42)
                          for _, group in part.groupby(TARGET)]).sample(frac=1, random_state=42)
        with open(FOLDER / f"{name}.jsonl", "w", encoding="utf-8") as file:
            for index, row in rows.iterrows():
                file.write(json.dumps(example(row, usual.loc[index], tables["spread"])) + "\n")
        print(f"{name}: {len(rows)} examples")


if __name__ == "__main__":
    main()
