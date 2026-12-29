"""What the assistant is allowed to do. Every tool only reads data."""
from src.assistant.search import search
from src.db.connection import read_frame
from src.monitoring.live import describe, latest_status, usual_values


def tower_report(predictor, tower_id):
    status = latest_status(predictor, tower_id=tower_id)
    if status.empty:
        return {"error": f"There is no tower called {tower_id}"}
    row = status.iloc[0]
    return {
        "tower_id": tower_id, "time": row["time"].isoformat(), "verdict": row["verdict"],
        "confidence": round(float(row["confidence"]), 2),
        "evidence": describe(row, usual_values(predictor, row), predictor.spread),
        "forecast_load_in_1h": round(float(row["forecast_load_1h"]), 1),
    }


def unhealthy_towers(predictor):
    status = latest_status(predictor)
    bad = status[status["verdict"] != "normal"] if len(status) else status
    return {"towers_checked": len(status), "unhealthy": [
        {"tower_id": r["tower_id"], "verdict": r["verdict"],
         "confidence": round(float(r["confidence"]), 2)} for _, r in bad.iterrows()]}


def recent_tickets(tower_id=None):
    tickets = read_frame(
        """SELECT id, tower_id, verdict, status, first_seen, evidence, engineer_note,
                  confirmed_fault FROM tickets
           WHERE %(t)s::text IS NULL OR tower_id = %(t)s
           ORDER BY first_seen DESC LIMIT 5""", {"t": tower_id})
    return {"tickets": [
        {k: (v.isoformat() if k == "first_seen" else v) for k, v in row.items() if v is not None}
        for row in tickets.astype(object).where(tickets.notna(), None).to_dict("records")]}


def search_runbooks(question):
    return {"results": search(question)}


TOWER = {"tower_id": {"type": "string", "description": "For example TWR003"}}


def schema(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": list(required)}}}


SCHEMAS = [
    schema("tower_report", "Current verdict, evidence and load forecast for one tower",
           TOWER, ["tower_id"]),
    schema("unhealthy_towers", "List every tower that has a problem right now"),
    schema("recent_tickets", "Newest tickets, for all towers or one tower", TOWER),
    schema("search_runbooks", "Search the runbooks for causes, checks and fixes",
           {"question": {"type": "string"}}, ["question"]),
]


def run_tool(predictor, name, arguments):
    """Run one tool. Mistakes go back to the model as text, so it can correct itself."""
    try:
        if name == "tower_report":
            return tower_report(predictor, str(arguments["tower_id"]).upper())
        if name == "unhealthy_towers":
            return unhealthy_towers(predictor)
        if name == "recent_tickets":
            tower_id = arguments.get("tower_id")
            return recent_tickets(str(tower_id).upper() if tower_id else None)
        if name == "search_runbooks":
            return search_runbooks(str(arguments["question"]))
        return {"error": f"Unknown tool {name}"}
    except (KeyError, TypeError, AttributeError) as error:
        return {"error": f"Wrong arguments: {error}"}
