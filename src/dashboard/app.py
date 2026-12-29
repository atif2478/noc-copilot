"""Dashboard for engineers. It only talks to the API, never to the database."""
import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
# The address the browser uses. In Docker it differs from the one between containers.
MAP_URL = os.getenv("PUBLIC_API_URL", "http://127.0.0.1:8000") + "/map/"
HEADERS = {"X-API-Key": os.getenv("API_KEY", "")}
BLUE, GREY = "#2563EB", "#9CA3AF"
NAMES = {"normal": "Normal", "congestion": "Congestion", "interference": "Interference",
         "hardware_failure": "Hardware failure", "unknown_issue": "Unknown issue"}
ICONS = {"normal": "🟢", "congestion": "🟠", "interference": "🟣",
         "hardware_failure": "🔴", "unknown_issue": "🟡"}
COLORS = {"congestion": "#EA580C", "interference": "#7C3AED",
          "hardware_failure": "#DC2626", "unknown_issue": "#CA8A04"}
KPIS = {"load_pct": "Load (%)", "active_users": "Active users",
        "throughput_mbps": "Speed (Mbps)", "latency_ms": "Latency (ms)",
        "call_drop_rate_pct": "Call drop rate (%)", "sinr_db": "Signal quality (dB)"}


def call(method, path, timeout=60, **options):
    """Ask the API. On a problem, show a message and return None."""
    try:
        response = httpx.request(method, API_URL + path, headers=HEADERS, timeout=timeout,
                                 **options)
    except httpx.TimeoutException:
        st.error("This took too long. Please try again.")
        return None
    except httpx.HTTPError:
        st.error(f"The API at {API_URL} is not answering. Is it running?")
        return None
    if response.is_error:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        st.error(detail if isinstance(detail, str) else f"Request failed ({response.status_code})")
        return None
    return response.json()


def label(verdict):
    return f"{ICONS[verdict]} {NAMES[verdict]}"


def when(value):
    return pd.to_datetime(value).strftime("%d %b %Y, %H:%M UTC")


@st.fragment(run_every=5)
def overview():
    towers = call("GET", "/towers")
    waiting = call("GET", "/tickets", params={"status": "proposed", "limit": 500})
    if towers is None or waiting is None:
        return
    if not towers:
        st.info("There are no readings yet. Load the data first.")
        return
    problems = [t for t in towers if t["verdict"] != "normal"]
    columns = st.columns(3)
    columns[0].metric("Towers", len(towers))
    columns[1].metric("With a problem now", len(problems))
    columns[2].metric("Tickets waiting for you", len(waiting))

    order = sorted(towers, key=lambda t: (t["verdict"] == "normal", t["tower_id"]))
    st.dataframe(
        pd.DataFrame([{
            "Tower": t["tower_id"], "Status": label(t["verdict"]),
            "Load now": t["readings"]["load_pct"], "Load in 1 hour": t["forecast_load_in_1h"],
            "Speed (Mbps)": t["readings"]["throughput_mbps"],
            "Call drops (%)": t["readings"]["call_drop_rate_pct"],
            "Signal quality (dB)": t["readings"]["sinr_db"],
        } for t in order]),
        hide_index=True, width="stretch", height=38 * len(order) + 40,
        column_config={
            "Load now": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.0f%%"),
            "Load in 1 hour": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.0f%%"),
        })
    st.caption(f"Latest reading: {when(towers[0]['time'])}. Refreshes every 5 seconds.")


def tower_page():
    towers = call("GET", "/towers")
    if not towers:
        return
    left, right = st.columns([2, 1])
    tower_id = left.selectbox("Tower", [t["tower_id"] for t in towers])
    hours = right.selectbox("Period", [6, 24, 72, 168], index=1,
                            format_func=lambda h: f"{h} hours" if h < 72 else f"{h // 24} days")
    status = next(t for t in towers if t["tower_id"] == tower_id)
    history = call("GET", f"/towers/{tower_id}/history", params={"hours": hours})
    if history is None:
        return

    st.subheader(label(status["verdict"]))
    st.write(f"Compared with usual: {status['evidence']}.")
    columns = st.columns(6)
    for column, (kpi, name) in zip(columns, KPIS.items()):
        column.metric(name, f"{status['readings'][kpi]:.1f}",
                      help=f"Usual for this hour: {status['usual'][kpi]:.1f}")

    data = pd.DataFrame(history)
    data["time"] = pd.to_datetime(data["time"])
    kpi = st.selectbox("Chart", list(KPIS), format_func=KPIS.get)
    chart = go.Figure()
    chart.add_scatter(x=data["time"], y=data[kpi], name=KPIS[kpi], line={"color": BLUE, "width": 2})
    if kpi == "load_pct":
        chart.add_scatter(x=data["time"] + pd.Timedelta(hours=1), y=data["forecast_load_1h"],
                          name="Forecast made 1 hour earlier",
                          line={"color": GREY, "width": 2, "dash": "dot"})
    for verdict, color in COLORS.items():
        part = data[data["verdict"] == verdict]
        if len(part):
            chart.add_scatter(x=part["time"], y=part[kpi], name=NAMES[verdict], mode="markers",
                              marker={"color": color, "size": 8})
    chart.update_layout(height=360, margin={"l": 0, "r": 0, "t": 10, "b": 0},
                        yaxis_title=KPIS[kpi], hovermode="x unified",
                        legend={"orientation": "h", "y": -0.2})
    st.plotly_chart(chart, width="stretch")


def decide(ticket, action, engineer, note, fault=None):
    if len(engineer.strip()) < 2:
        st.warning("Enter your name in the sidebar first.")
        return
    done = call("POST", f"/tickets/{ticket['id']}/decision", json={
        "action": action, "engineer": engineer.strip(), "note": note,
        "seen_verdict": ticket["verdict"], "confirmed_fault": fault})
    if done:
        st.toast(f"Ticket {done['id']} is now {done['status']}")
        st.rerun()


def tickets_page(engineer):
    choice = st.segmented_control("Show", ["proposed", "approved", "resolved", "rejected"],
                                  default="proposed", format_func=str.capitalize)
    tickets = call("GET", "/tickets", params={"status": choice} if choice else {})
    if tickets is None:
        return
    if not tickets:
        st.info("No tickets here.")
    for ticket in tickets:
        with st.container(border=True):
            st.markdown(f"**#{ticket['id']} · {ticket['tower_id']} · {label(ticket['verdict'])}**")
            st.caption(f"First seen {when(ticket['first_seen'])} · "
                       f"last seen {when(ticket['last_seen'])}")
            st.write(f"**Evidence:** {ticket['evidence']}")
            st.write(f"**Suggested fix:** {ticket['recommended_action']}")
            if ticket["engineer"]:
                st.write(f"**{ticket['engineer']}:** {ticket['engineer_note'] or 'no note'}")
            key = ticket["id"]
            if ticket["status"] == "proposed":
                note = st.text_input("Note (optional)", key=f"note{key}")
                yes, no, _ = st.columns([1, 1, 4])
                if yes.button("Approve", key=f"yes{key}", type="primary"):
                    decide(ticket, "approve", engineer, note)
                if no.button("Reject", key=f"no{key}"):
                    decide(ticket, "reject", engineer, note)
            elif ticket["status"] == "approved":
                options = ["congestion", "interference", "hardware_failure", "normal", "other"]
                fault = st.selectbox(
                    "What was the real cause?", options, index=None, key=f"fault{key}",
                    format_func=lambda f: {"normal": "Nothing was wrong", "other": "Something else"}
                    .get(f) or NAMES[f])
                note = st.text_input("What fixed it?", key=f"note{key}")
                if st.button("Resolve", key=f"done{key}", type="primary", disabled=fault is None):
                    decide(ticket, "resolve", engineer, note, fault)
            elif ticket["confirmed_fault"]:
                st.write(f"**Real cause:** {ticket['confirmed_fault'].replace('_', ' ')}")


def assistant_page():
    st.caption("Ask about a tower, current problems or how to fix a fault. "
               "The assistant cannot change the network.")
    messages = st.session_state.setdefault("messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("details"):
                st.caption(message["details"])
    question = st.chat_input("For example: What is wrong with TWR003?")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    history = [{"role": m["role"], "content": m["content"][:4000]} for m in messages[-6:]]
    with st.chat_message("assistant"):
        with st.spinner("Checking..."):
            reply = call("POST", "/chat", timeout=900,
                         json={"question": question, "history": history})
        if reply is None:
            return
        sources = ", ".join(reply["sources"]) or "none"
        details = f"Runbook sections found: {sources} · Answer by: {reply['mode']}"
        if reply.get("problem"):
            details += f" · {reply['problem']}"
        st.markdown(reply["answer"])
        st.caption(details)
    messages += [{"role": "user", "content": question},
                 {"role": "assistant", "content": reply["answer"], "details": details}]


def map_page():
    st.iframe(MAP_URL, height=720)
    st.link_button("Open the map on the full screen", MAP_URL)


def model_page():
    info, drift = call("GET", "/model"), call("GET", "/drift")
    if info is None or drift is None:
        return
    alerts = info["test"]["alerts"]
    st.write(f"Version **{info['version']}** · classifier **{info['classifier']}** · "
             f"forecaster **{info['forecaster']}**")
    columns = st.columns(4)
    columns[0].metric("Faults caught (test)", f"{alerts['caught_share']:.0%}")
    columns[1].metric("Median time to alert", f"{alerts['median_delay_min']:.0f} min")
    columns[2].metric("False alarms per tower per week",
                      f"{alerts['false_alarms_per_tower_week']:.2f}")
    feedback = info["engineer_feedback"]
    columns[3].metric("Diagnoses engineers confirmed",
                      f"{feedback['correct']} of {feedback['reviewed']}")
    st.subheader("Test scores per reading")
    scores = pd.DataFrame(info["test"]["per_fault"]).T.rename(index=NAMES)
    st.dataframe(scores.rename(columns=str.capitalize), width="stretch")
    st.subheader("Drift in the last 7 days")
    st.dataframe(pd.DataFrame([
        {"Reading": KPIS[k], "Drift score": v,
         "Result": "Changed" if v > drift["limit"] else "Stable"}
        for k, v in drift["psi"].items()]), hide_index=True, width="stretch")
    st.caption(f"A score above {drift['limit']} means the data has clearly changed "
               "and the models should be retrained.")
    st.caption("All results come from simulated data.")


st.set_page_config(page_title="NOC Copilot", page_icon="📡", layout="wide")
st.sidebar.title("📡 NOC Copilot")
PAGES = ["Overview", "3D map", "Tower", "Tickets", "Assistant", "Model health"]
page = st.sidebar.radio("Page", PAGES)
name = st.sidebar.text_input("Your name", help="Saved with every ticket decision")
st.title(page)
if page == "Overview":
    overview()
elif page == "3D map":
    map_page()
elif page == "Tower":
    tower_page()
elif page == "Tickets":
    tickets_page(name)
elif page == "Assistant":
    assistant_page()
else:
    model_page()
