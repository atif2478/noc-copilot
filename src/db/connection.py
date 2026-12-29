"""One place that knows how to reach the database."""
import os

import pandas as pd
import psycopg
from dotenv import load_dotenv

load_dotenv()


def connect():
    return psycopg.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "5433")),
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        dbname=os.environ["DB_NAME"],
        options="-c timezone=UTC",
        connect_timeout=10,
    )


def read_frame(sql, params=()):
    """Run a query and return the result as a DataFrame."""
    with connect() as conn:
        cursor = conn.execute(sql, params)
        columns = [column.name for column in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=columns)
