"""Create the KPI table and load the simulated data into it."""
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

COLUMNS = ["time", "tower_id", "load_pct", "active_users", "throughput_mbps",
           "latency_ms", "call_drop_rate_pct", "sinr_db", "fault_type"]


def main():
    load_dotenv()
    data = pd.read_csv("data/raw/kpis.csv").rename(columns={"timestamp": "time"})
    schema = Path("src/db/schema.sql").read_text()

    with psycopg.connect(
        host="127.0.0.1",
        port=5433,
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        dbname=os.environ["DB_NAME"],
    ) as conn:
        conn.execute(schema)
        # Empty the table first, so running the script twice gives no duplicates.
        conn.execute("TRUNCATE kpi_readings")

        copy_sql = f"COPY kpi_readings ({', '.join(COLUMNS)}) FROM STDIN"
        with conn.cursor().copy(copy_sql) as copy:
            for row in data[COLUMNS].itertuples(index=False, name=None):
                copy.write_row(row)

        query = "SELECT fault_type, COUNT(*) FROM kpi_readings GROUP BY fault_type ORDER BY 2 DESC"
        for fault, count in conn.execute(query):
            print(f"{fault:18} {count}")


if __name__ == "__main__":
    main()
    