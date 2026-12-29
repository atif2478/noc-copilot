"""Replay the held-back readings as if they were arriving from the network."""
import argparse
import os
import time

import httpx
import pandas as pd

from src.db.connection import connect, read_frame
from src.db.load_data import COLUMNS

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def wait_for_api():
    for _ in range(30):
        try:
            httpx.get(f"{API_URL}/health", timeout=10).raise_for_status()
            return
        except httpx.HTTPError:
            time.sleep(2)
    raise SystemExit(f"The API at {API_URL} is not answering. Start it first.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=3, help="seconds between readings")
    parser.add_argument("--steps", type=int, help="stop after this many readings")
    args = parser.parse_args()
    wait_for_api()

    live = pd.read_csv("data/raw/live.csv", parse_dates=["timestamp"])
    live = live.rename(columns={"timestamp": "time"})
    # Continue from where the last run stopped.
    newest = read_frame("SELECT max(time) AS newest FROM kpi_readings")["newest"].iloc[0]
    live = live[live["time"] > newest]
    if live.empty:
        print("All live readings have been replayed. Reload the data to start again.")
        return

    insert = (f"INSERT INTO kpi_readings ({', '.join(COLUMNS)}) "
              f"VALUES ({', '.join(['%s'] * len(COLUMNS))}) ON CONFLICT DO NOTHING")
    headers = {"X-API-Key": os.environ["API_KEY"]}
    for step, (moment, rows) in enumerate(live.groupby("time"), start=1):
        with connect() as conn, conn.cursor() as cursor:
            cursor.executemany(insert, list(rows[COLUMNS].itertuples(index=False, name=None)))
        try:
            response = httpx.post(f"{API_URL}/monitor/check", headers=headers, timeout=30)
            response.raise_for_status()
            opened = response.json()["opened_tickets"]
            print(f"{moment:%Y-%m-%d %H:%M}  new tickets: {opened or 'none'}", flush=True)
        except httpx.HTTPError as error:
            print(f"{moment:%Y-%m-%d %H:%M}  API check failed: {error}", flush=True)
        if args.steps and step >= args.steps:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
