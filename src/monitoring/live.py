"""Check the newest readings and open tickets for confirmed problems."""
from datetime import timedelta

from src.db.connection import connect, read_frame
from src.models.features import KPIS
from src.models.predictor import confirmed

WINDOW = timedelta(hours=3)          # enough history for every feature
SAME_INCIDENT = timedelta(hours=2)   # a gap longer than this means a new incident

ACTIONS = {
    "congestion": "Move traffic to nearby towers and check whether capacity should be added.",
    "interference": "Run a spectrum scan and review the tower's frequency and antenna settings.",
    "hardware_failure": "Check hardware alarms, try a remote restart, then send a technician.",
    "unknown_issue": "Readings are unusual but match no known fault. Investigate manually.",
}
LABELS = {
    "load_pct": "load", "active_users": "active users", "throughput_mbps": "speed (Mbps)",
    "latency_ms": "latency (ms)", "call_drop_rate_pct": "call drop rate (%)",
    "sinr_db": "signal quality (dB)",
}


def readings(at=None, window=WINDOW, tower_id=None):
    """Readings in the window that ends at `at`, or at the newest reading."""
    return read_frame(
        f"""SELECT time, tower_id, {', '.join(KPIS)} FROM kpi_readings
            WHERE time > COALESCE(%(at)s::timestamptz, (SELECT max(time) FROM kpi_readings))
                         - %(window)s::interval
              AND time <= COALESCE(%(at)s::timestamptz, (SELECT max(time) FROM kpi_readings))
              AND (%(tower)s::text IS NULL OR tower_id = %(tower)s)
            ORDER BY tower_id, time""",
        {"at": at, "window": window, "tower": tower_id})


def usual_values(predictor, row):
    table = predictor.bundle["tables"]["usual"]
    return table.loc[(row["tower_id"], row["time"].dayofweek >= 5, row["time"].hour)]


def describe(row, usual, spread):
    """The three most unusual readings, in plain words."""
    change = {k: (row[k] - usual[k]) / spread[k] for k in KPIS}
    top = sorted(change, key=lambda k: abs(change[k]), reverse=True)[:3]
    return "; ".join(f"{LABELS[k]} is {row[k]:.1f}, usually {usual[k]:.1f}" for k in top)


def latest_status(predictor, at=None, tower_id=None):
    """Newest verdict for each tower, joined with its readings."""
    data = readings(at, tower_id=tower_id)
    if data.empty:
        return data
    scored = predictor.score(data)
    scored["confirmed"] = confirmed(scored)
    return scored.groupby("tower_id").tail(1).merge(data, on=["time", "tower_id"])


def check_latest(predictor):
    """Save a prediction for every tower and open or update tickets."""
    status = latest_status(predictor)
    opened = []
    with connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(7001)")  # one check at a time
        for _, row in status.iterrows():
            conn.execute(
                """INSERT INTO predictions
                       (time, tower_id, model_version, verdict, confidence, unusual)
                   VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (row["time"], row["tower_id"], predictor.version, row["verdict"],
                 float(row["confidence"]), bool(row["unusual"])))
            if not row["confirmed"]:
                continue

            verdict, time = row["verdict"], row["time"]
            evidence = describe(row, usual_values(predictor, row), predictor.spread)
            last = conn.execute(
                """SELECT id, status FROM tickets WHERE tower_id = %s AND last_seen >= %s
                   ORDER BY last_seen DESC LIMIT 1""",
                (row["tower_id"], time - SAME_INCIDENT)).fetchone()
            if last is None:
                ticket_id = conn.execute(
                    """INSERT INTO tickets (tower_id, verdict, first_seen, last_seen,
                                            evidence, recommended_action)
                       VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                    (row["tower_id"], verdict, time, time, evidence, ACTIONS[verdict]),
                ).fetchone()[0]
                opened.append(ticket_id)
            else:
                conn.execute("UPDATE tickets SET last_seen = %s WHERE id = %s", (time, last[0]))
                # Once an engineer has decided, the diagnosis is no longer changed.
                conn.execute(
                    """UPDATE tickets SET verdict = %s, evidence = %s,
                              recommended_action = %s, updated_at = now()
                       WHERE id = %s AND status = 'proposed'""",
                    (verdict, evidence, ACTIONS[verdict], last[0]))
    return {"checked": len(status), "opened_tickets": opened}
