"""API between the models, the database and the dashboard."""
import os
import pathlib
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.api import map_view
from src.assistant.agent import answer
from src.db.connection import connect, read_frame
from src.models.features import KPIS
from src.models.predictor import MODEL_PATH, Predictor
from src.monitoring.drift import check_drift
from src.monitoring.live import check_latest, describe, latest_status, readings, usual_values
from src.simulator.layout import city

REQUESTS = Counter("noc_requests_total", "Requests", ["route", "status"])
LATENCY = Histogram("noc_request_seconds", "Time per request", ["route"])
VERDICTS = Gauge("noc_towers_by_verdict", "Towers per verdict at the last check", ["verdict"])
OPENED = Counter("noc_tickets_opened_total", "Tickets opened")
CHATS = Counter("noc_chats_total", "Assistant answers", ["mode"])
DRIFT = Gauge("noc_drift_psi", "Drift score per KPI", ["kpi"])

ALL_VERDICTS = ["normal", "congestion", "interference", "hardware_failure", "unknown_issue"]
FaultName = Literal["normal", "congestion", "interference", "hardware_failure", "other"]
TowerId = Annotated[str, Path(pattern=r"^TWR\d{3}$")]


class ModelStore:
    """Holds the models and picks up a new version when retraining replaces the file."""

    def __init__(self):
        self.lock = threading.Lock()
        self.predictor, self.modified = None, None

    def get(self):
        with self.lock:
            modified = MODEL_PATH.stat().st_mtime_ns
            if modified != self.modified:
                self.predictor, self.modified = Predictor.load(), modified
            return self.predictor


store = ModelStore()


@asynccontextmanager
async def lifespan(app):
    if not os.getenv("API_KEY"):
        raise RuntimeError("Set API_KEY in .env before starting the API")
    store.get()
    yield


app = FastAPI(title="NOC Copilot API", lifespan=lifespan)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    start = datetime.now()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Use the route pattern, not the real path, to keep the number of labels small.
        route = getattr(request.scope.get("route"), "path", "unknown")
        REQUESTS.labels(route, status).inc()
        LATENCY.labels(route).observe((datetime.now() - start).total_seconds())


def require_key(x_api_key: Annotated[str, Header()] = ""):
    if not secrets.compare_digest(x_api_key.encode(), os.environ["API_KEY"].encode()):
        raise HTTPException(401, "Missing or wrong API key")


def as_utc(moment):
    return moment.replace(tzinfo=timezone.utc) if moment and moment.tzinfo is None else moment


def records(frame):
    """Rows as plain dictionaries, with missing values as null."""
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def status_row(predictor, row):
    usual = usual_values(predictor, row)
    return {
        "tower_id": row["tower_id"], "time": row["time"], "verdict": row["verdict"],
        "confirmed": bool(row["confirmed"]),
        "classifier": {"label": row["label"], "confidence": round(float(row["confidence"]), 3)},
        "unusual": bool(row["unusual"]),
        "readings": {k: round(float(row[k]), 2) for k in KPIS},
        "usual": {k: round(float(usual[k]), 2) for k in KPIS},
        "evidence": describe(row, usual, predictor.spread),
        "forecast_load_in_1h": round(float(row["forecast_load_1h"]), 1),
    }


@app.get("/health")
def health():
    read_frame("SELECT 1 AS ok")
    return {"status": "ok", "model_version": store.get().version}


@app.get("/towers")
def towers():
    predictor = store.get()
    return [status_row(predictor, r) for _, r in latest_status(predictor).iterrows()]


@app.get("/towers/{tower_id}/status")
def tower_status(tower_id: TowerId, at: datetime | None = None):
    predictor = store.get()
    status = latest_status(predictor, as_utc(at), tower_id)
    if status.empty:
        raise HTTPException(404, "No readings for this tower and time")
    return status_row(predictor, status.iloc[0])


@app.get("/towers/{tower_id}/history")
def tower_history(tower_id: TowerId, hours: Annotated[int, Query(ge=1, le=336)] = 24,
                  at: datetime | None = None):
    # Three extra hours give the first visible readings their full history.
    data = readings(as_utc(at), timedelta(hours=hours + 3), tower_id)
    if data.empty:
        raise HTTPException(404, "No readings for this tower and time")
    scored = store.get().score(data)[["time", "verdict", "forecast_load_1h"]]
    data = data.merge(scored, on="time")
    return records(data[data["time"] > data["time"].max() - timedelta(hours=hours)])


@app.post("/monitor/check", dependencies=[Depends(require_key)])
def monitor_check():
    predictor = store.get()
    result = check_latest(predictor)
    OPENED.inc(len(result["opened_tickets"]))
    counts = latest_status(predictor)["verdict"].value_counts()
    for verdict in ALL_VERDICTS:
        VERDICTS.labels(verdict).set(int(counts.get(verdict, 0)))
    return result


@app.get("/tickets")
def tickets(status: Literal["proposed", "approved", "rejected", "resolved"] | None = None,
            limit: Annotated[int, Query(ge=1, le=500)] = 100):
    return records(read_frame(
        """SELECT * FROM tickets WHERE %(s)s::text IS NULL OR status = %(s)s
           ORDER BY last_seen DESC, id DESC LIMIT %(l)s""", {"s": status, "l": limit}))


class Decision(BaseModel):
    action: Literal["approve", "reject", "resolve"]
    engineer: str = Field(min_length=2, max_length=80)
    seen_verdict: str  # what the engineer saw, in case the diagnosis changed meanwhile
    note: str = Field("", max_length=1000)
    confirmed_fault: FaultName | None = None


@app.post("/tickets/{ticket_id}/decision", dependencies=[Depends(require_key)])
def decide(ticket_id: int, decision: Decision):
    if decision.action == "resolve" and decision.confirmed_fault is None:
        raise HTTPException(422, "Say what the fault really was before resolving")
    needs, becomes = {"approve": ("proposed", "approved"), "reject": ("proposed", "rejected"),
                      "resolve": ("approved", "resolved")}[decision.action]
    with connect() as conn:
        ticket = conn.execute("SELECT status, verdict FROM tickets WHERE id = %s FOR UPDATE",
                              (ticket_id,)).fetchone()
        if ticket is None:
            raise HTTPException(404, "No such ticket")
        if ticket[0] != needs:
            raise HTTPException(409, f"This ticket is already {ticket[0]}")
        if ticket[1] != decision.seen_verdict:
            raise HTTPException(409, f"The diagnosis changed to {ticket[1]}. Please review again.")
        conn.execute(
            """UPDATE tickets SET status = %s, engineer = %s,
                      engineer_note = COALESCE(NULLIF(%s, ''), engineer_note),
                      confirmed_fault = COALESCE(%s, confirmed_fault), updated_at = now()
               WHERE id = %s""",
            (becomes, decision.engineer, decision.note, decision.confirmed_fault, ticket_id))
    return {"id": ticket_id, "status": becomes}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    history: list[Message] = Field(default=[], max_length=20)


@app.post("/chat", dependencies=[Depends(require_key)])
def chat(body: Question):
    result = answer(store.get(), body.question, [m.model_dump() for m in body.history])
    CHATS.labels(result["mode"]).inc()
    return result


@app.get("/model")
def model():
    bundle = store.get().bundle
    feedback = read_frame(
        """SELECT count(*) AS reviewed,
                  count(*) FILTER (WHERE verdict = confirmed_fault) AS correct
           FROM tickets WHERE confirmed_fault IS NOT NULL""").iloc[0]
    return {"version": bundle["version"], "classifier": bundle["classifier"]["name"],
            "forecaster": bundle["forecaster"]["method"],
            "forecast_errors": bundle["forecaster"]["errors"], "test": bundle["metrics"],
            "engineer_feedback": {k: int(v) for k, v in feedback.items()}}


@app.get("/drift")
def drift():
    report = check_drift(store.get())
    for kpi, score in report["psi"].items():
        DRIFT.labels(kpi).set(score)
    return report


@app.get("/map/city")
def map_city():
    return city()


@app.get("/map/timeline")
def map_timeline(hours: Annotated[int, Query(ge=1, le=72)] = 24, at: datetime | None = None):
    result = map_view.timeline(store.get(), hours, as_utc(at))
    if result is None:
        raise HTTPException(404, "No readings for this time")
    return result


@app.get("/map/what-if")
def map_what_if(tower_id: Annotated[str, Query(pattern=r"^TWR\d{3}$")],
                fault: Literal["congestion", "interference", "hardware_failure"],
                severity: Annotated[float, Query(ge=0.1, le=1)] = 0.9,
                at: datetime | None = None):
    result = map_view.what_if(store.get(), tower_id, fault, severity, as_utc(at))
    if result is None:
        raise HTTPException(404, "Not enough readings for this tower and time")
    return result


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# After the routes above, so that /map/city and the others are found first.
STATIC = pathlib.Path(__file__).with_name("static")
app.mount("/map", StaticFiles(directory=STATIC / "map", html=True), name="map")
