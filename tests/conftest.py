"""Tests use their own database, noc_test, so your real data is never touched."""
import os

import psycopg
import pytest

os.environ["EMBEDDINGS"] = "off"
os.environ["API_KEY"] = "test-key"
os.environ["LLM_BASE_URL"] = ""
os.environ["LLM_MODEL"] = ""

from src.db import connection  # noqa: E402,F401  (reads .env)

REAL_DB = os.environ["DB_NAME"]
os.environ["DB_NAME"] = "noc_test"


@pytest.fixture(scope="session")
def bundle():
    """Train small, real models on 40 days of data."""
    import mlflow

    from src.pipeline.train_all import build_bundle
    from src.simulator.generate import generate

    mlflow.set_tracking_uri("sqlite:///:memory:")
    data, _ = generate(days=40)
    data = data.rename(columns={"timestamp": "time"})
    result = build_bundle(data)
    result["metrics"] = {}
    return result, data


@pytest.fixture(scope="session")
def database(bundle):
    from src.assistant.search import build_index
    from src.db.load_data import load

    admin = {"host": os.getenv("DB_HOST", "127.0.0.1"), "port": os.getenv("DB_PORT", "5433"),
             "user": os.environ["DB_USER"], "password": os.environ["DB_PASSWORD"],
             "dbname": REAL_DB, "autocommit": True}
    with psycopg.connect(**admin) as conn:
        conn.execute("DROP DATABASE IF EXISTS noc_test WITH (FORCE)")
        conn.execute("CREATE DATABASE noc_test")
    load(bundle[1])
    build_index()
    yield
    with psycopg.connect(**admin) as conn:
        conn.execute("DROP DATABASE IF EXISTS noc_test WITH (FORCE)")


@pytest.fixture
def predictor(bundle, database):
    from src.models.predictor import Predictor

    return Predictor(bundle[0])


@pytest.fixture
def client(predictor, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main

    monkeypatch.setattr(main.store, "get", lambda: predictor)
    with TestClient(main.app) as test_client:
        yield test_client
