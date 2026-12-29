import pytest

from src.db.connection import connect

KEY = {"X-API-Key": "test-key"}


@pytest.fixture
def ticket(database):
    with connect() as conn:
        conn.execute("TRUNCATE tickets")
        return conn.execute(
            """INSERT INTO tickets (tower_id, verdict, first_seen, last_seen, evidence,
                                    recommended_action)
               VALUES ('TWR001', 'congestion', now(), now(), 'e', 'a') RETURNING id"""
        ).fetchone()[0]


def decide(client, ticket, **changes):
    body = {"action": "approve", "engineer": "Atif", "seen_verdict": "congestion", **changes}
    return client.post(f"/tickets/{ticket}/decision", json=body, headers=KEY)


def test_reading_endpoints(client):
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/towers").json()) == 10
    status = client.get("/towers/TWR001/status").json()
    assert 0 <= status["forecast_load_in_1h"] <= 100
    assert len(client.get("/towers/TWR001/history?hours=24").json()) == 96
    assert set(client.get("/drift").json()["psi"]) == set(status["readings"])
    assert "noc_requests_total" in client.get("/metrics").text


def test_bad_requests_are_refused(client):
    assert client.get("/towers/TWR999/status").status_code == 404
    assert client.get("/towers/x'; DROP TABLE tickets/status").status_code == 422
    assert client.get("/towers/TWR001/status?at=2020-01-01T00:00:00").status_code == 404
    assert client.post("/monitor/check").status_code == 401
    assert client.post("/chat", json={"question": "hello"}).status_code == 401


def test_a_known_fault_is_named(client, bundle):
    """Ask about the middle of a strong hardware fault."""
    data = bundle[1]
    worst = data[data["fault_type"] == "hardware_failure"].nlargest(1, "call_drop_rate_pct").iloc[0]
    status = client.get(f"/towers/{worst['tower_id']}/status",
                        params={"at": worst["time"].isoformat()}).json()
    assert status["verdict"] == "hardware_failure"


def test_evidence_for_interference_names_signal_quality(client, bundle):
    data = bundle[1]
    worst = data[data["fault_type"] == "interference"].nsmallest(1, "sinr_db").iloc[0]
    status = client.get(f"/towers/{worst['tower_id']}/status",
                        params={"at": worst["time"].isoformat()}).json()
    assert "signal quality" in status["evidence"]


def test_ticket_life_cycle(client, ticket):
    assert decide(client, ticket).json()["status"] == "approved"
    assert decide(client, ticket).status_code == 409  # already decided
    assert decide(client, ticket, action="resolve").status_code == 422  # real cause missing
    done = decide(client, ticket, action="resolve", confirmed_fault="interference", note="Fixed")
    assert done.json()["status"] == "resolved"
    row = client.get("/tickets?status=resolved").json()[0]
    assert (row["engineer"], row["engineer_note"]) == ("Atif", "Fixed")


def test_changed_diagnosis_must_be_reviewed_again(client, ticket):
    assert decide(client, ticket, seen_verdict="interference").status_code == 409
    assert decide(client, 999999).status_code == 404


def test_monitor_opens_one_ticket_per_incident(client, bundle, predictor):
    """Replay a real fault: it must give exactly one ticket, however long it lasts."""
    with connect() as conn:
        conn.execute("TRUNCATE tickets, predictions")
        newest = conn.execute("SELECT max(time) FROM kpi_readings").fetchone()[0]
        for step in range(1, 5):
            conn.execute(
                """INSERT INTO kpi_readings
                   SELECT %s + %s * interval '15 min', 'TWR001', 12, 10, 6, 45, 3.0, 15,
                          'hardware_failure'""", (newest, step))
    try:
        # The first check sees several bad readings, the second is the same incident.
        first = client.post("/monitor/check", headers=KEY).json()
        second = client.post("/monitor/check", headers=KEY).json()
        assert len(first["opened_tickets"]) == 1 and second["opened_tickets"] == []
        assert client.get("/tickets").json()[0]["verdict"] == "hardware_failure"
    finally:
        with connect() as conn:
            conn.execute("DELETE FROM kpi_readings WHERE time > %s", (newest,))


def test_chat(client):
    reply = client.post("/chat", headers=KEY, json={"question": "How do I fix interference?"})
    assert reply.json()["sources"][0].startswith("Interference")
