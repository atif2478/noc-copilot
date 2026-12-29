"""Create the tables and load the simulated history."""
from pathlib import Path

import pandas as pd

from src.db.connection import connect

COLUMNS = ["time", "tower_id", "load_pct", "active_users", "throughput_mbps",
           "latency_ms", "call_drop_rate_pct", "sinr_db", "fault_type"]


def load(data):
    schema = Path(__file__).with_name("schema.sql").read_text()
    with connect() as conn:
        conn.execute(schema)
        # Start clean, so running the script twice gives no duplicates.
        conn.execute("TRUNCATE kpi_readings, predictions, tickets RESTART IDENTITY")
        copy_sql = f"COPY kpi_readings ({', '.join(COLUMNS)}) FROM STDIN"
        with conn.cursor().copy(copy_sql) as copy:
            for row in data[COLUMNS].itertuples(index=False, name=None):
                copy.write_row(row)


def main():
    data = pd.read_csv("data/raw/history.csv").rename(columns={"timestamp": "time"})
    load(data)
    print(f"Loaded {len(data)} readings")


if __name__ == "__main__":
    main()
