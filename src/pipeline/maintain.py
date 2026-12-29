"""Regular maintenance: check for drift and retrain when the data has changed."""
import argparse
import subprocess
import sys
import time

from src.models.predictor import Predictor
from src.monitoring.drift import check_drift


def run_once():
    report = check_drift(Predictor.load())
    print(f"Drift scores: {report['psi']}", flush=True)
    if not report["drifted"]:
        print("No significant drift. Nothing to do.", flush=True)
        return
    print(f"Drift in {report['drifted']}. Retraining.", flush=True)
    subprocess.run([sys.executable, "-m", "src.pipeline.train_all"], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--every-hours", type=float, help="keep running at this interval")
    args = parser.parse_args()
    while True:
        try:
            run_once()
        except Exception as error:
            if not args.every_hours:
                raise
            print(f"Maintenance failed, will try again: {error}", flush=True)
        if not args.every_hours:
            return
        time.sleep(args.every_hours * 3600)


if __name__ == "__main__":
    main()
