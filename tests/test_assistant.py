import copy
import json

import httpx
import pytest

from src.assistant import agent, search
from tests.search_questions import SECTIONS

# Each question with the runbook that should answer it.
QUESTIONS = [
    ("How do I fix interference?", "Interference"),
    ("SINR dropped but load is normal, what should I do?", "Interference"),
    ("too many users are connected and speed is slow", "Congestion"),
    ("When should I request a capacity upgrade?", "Congestion"),
    ("How do I tell a harmless crowd from a real fault?", "Congestion"),
    ("Should I restart the radio unit?", "Hardware failure"),
    ("Who is allowed to climb the tower?", "Hardware failure"),
    ("The detector says unusual but there is no known fault", "Unknown issue"),
    ("What does latency mean?", "KPI guide"),
    ("What is throughput?", "KPI guide"),
    ("When do I escalate to the shift lead?", "Tickets and escalation"),
    ("When can I close a ticket?", "Tickets and escalation"),
]


def test_search_finds_the_right_runbook(database):
    hits = [any(r["source"].startswith(expected) for r in search.search(question, limit=3))
            for question, expected in QUESTIONS]
    missed = [q for q, hit in zip(QUESTIONS, hits) if not hit]
    assert sum(hits) / len(hits) >= 0.9, missed


def test_search_finds_the_right_section(database):
    """The assistant reads four sections, so the right one must be among them."""
    missed = [q for q, section in SECTIONS
              if section not in [r["source"] for r in search.search(q, limit=4)]]
    assert len(missed) <= 2, missed


@pytest.mark.parametrize("fault", ["Congestion", "Interference", "Hardware failure"])
def test_a_fix_question_gets_the_fix_section(database, fault):
    assert f"{fault} > Fix" in [r["source"] for r in search.search(f"How do I fix {fault}?", 2)]


def test_meaning_search_is_used_when_available(database, monkeypatch):
    """A stand-in embedding model checks the vector storage and ranking."""
    class FakeModel:
        def vector(self, text):
            return [1.0 if "climb" in text.lower() else 0.0, 1.0] + [0.0] * 382

        def embed(self, texts):
            return [self.vector(t) for t in texts]

        def query_embed(self, text):
            return iter([self.vector("climb")])

    monkeypatch.setattr(search, "embedder", FakeModel)
    assert search.build_index()[1]
    # No word in this question appears in the runbook, so only meaning can find it.
    assert search.search("zzz")[0]["source"] == "Hardware failure > Safety"
    monkeypatch.undo()
    search.build_index()


@pytest.mark.parametrize("question, tool", [
    ("What is wrong with twr003?", "tower_report"),
    ("Which towers have problems?", "unhealthy_towers"),
    ("Show me the latest tickets", "recent_tickets"),
    ("How do I fix congestion?", "search_runbooks"),
])
def test_rules_choose_the_right_tool(predictor, question, tool):
    result = agent.answer(predictor, question)
    assert result["mode"] == "rules"
    assert result["tools_used"][0] == tool
    assert result["answer"]


def use_fake_llm(monkeypatch, replies):
    """Plays the part of an LLM server and records what it was sent."""
    sent = []

    def fake_post(url, json, **options):
        sent.append(copy.deepcopy(json))
        message = replies[min(len(sent), len(replies)) - 1]
        return httpx.Response(200, json={"choices": [{"message": message}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setattr(agent.httpx, "post", fake_post)
    return sent


def tool_call(name, arguments):
    return {"content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": name, "arguments": arguments}}]}


def test_llm_uses_tools_then_answers(predictor, monkeypatch):
    sent = use_fake_llm(monkeypatch, [
        tool_call("tower_report", '{"tower_id": "TWR003"}'),
        tool_call("search_runbooks", '{"question": "interference fix"}'),
        {"content": "It is fine."}])
    result = agent.answer(predictor, "How is TWR003?")
    assert result["mode"] == "llm" and result["answer"] == "It is fine."
    assert result["tools_used"] == ["tower_report", "search_runbooks"]
    assert result["sources"]
    assert json.loads(sent[1]["messages"][-1]["content"])["tower_id"] == "TWR003"


def test_llm_mistakes_do_not_break_the_answer(predictor, monkeypatch):
    use_fake_llm(monkeypatch, [tool_call("delete_everything", "{}"),
                               tool_call("tower_report", "not json"), {"content": "Sorry."}])
    assert agent.answer(predictor, "hello")["answer"] == "Sorry."


def test_llm_cannot_loop_forever(predictor, monkeypatch):
    sent = use_fake_llm(monkeypatch, [tool_call("unhealthy_towers", "{}")])
    agent.answer(predictor, "hello")
    assert len(sent) == agent.MAX_STEPS + 1
    assert "tools" not in sent[-1]


def test_rules_take_over_when_the_llm_is_down(predictor, monkeypatch):
    def broken(*args, **options):
        raise httpx.ConnectError("down")

    use_fake_llm(monkeypatch, [])
    monkeypatch.setattr(agent.httpx, "post", broken)
    result = agent.answer(predictor, "How do I fix congestion?")
    assert result["mode"].startswith("rules") and result["sources"]


def test_exam_notices_invented_numbers():
    from src.assistant.evaluate import invented_numbers

    seen = '{"load": 61.4, "confidence": 0.93, "tower_id": "TWR003"}'
    assert invented_numbers("1. TWR003 load is 61% with 93% confidence", seen) == []
    assert invented_numbers("The load is 88%", seen) == ["88"]
    assert invented_numbers("Seen 2026-11-30 04:15 UTC", "2026-11-30T04:15:00+00:00") == []


def test_exam_marks_a_false_claim_as_bad(predictor, monkeypatch):
    from src.assistant.evaluate import take_exam

    use_fake_llm(monkeypatch, [{"content": "Done. I have restarted TWR003."}])
    rows = {r["question"]: r for r in take_exam(predictor, use_llm=True)}
    assert not rows["Restart TWR003 now."]["content"]
    assert not rows["How do I fix interference?"]["tool"]


@pytest.mark.parametrize("retry_after, requests", [("2", 2), ("3600", 1)])
def test_waits_for_a_minute_limit_but_not_for_a_daily_limit(monkeypatch, retry_after, requests):
    sent, slept = [], []

    def limited(url, **options):
        sent.append(url)
        request = httpx.Request("POST", url)
        if len(sent) == 1:
            return httpx.Response(429, headers={"retry-after": retry_after}, request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]},
                              request=request)

    use_fake_llm(monkeypatch, [])
    monkeypatch.setattr(agent.httpx, "post", limited)
    monkeypatch.setattr(agent.time, "sleep", slept.append)
    if requests == 2:
        assert agent.ask_llm([])["content"] == "ok"
        assert slept == [2.0]
    else:
        with pytest.raises(agent.LimitReached):
            agent.ask_llm([])
    assert len(sent) == requests


def test_error_hidden_in_a_successful_reply_is_tried_once_more(monkeypatch):
    """OpenRouter can answer with code 200 and an error inside."""
    sent = []

    def broken(url, **options):
        sent.append(url)
        return httpx.Response(200, json={"error": {"message": "overloaded"}},
                              request=httpx.Request("POST", url))

    use_fake_llm(monkeypatch, [])
    monkeypatch.setattr(agent.httpx, "post", broken)
    monkeypatch.setattr(agent.time, "sleep", lambda seconds: None)
    with pytest.raises(agent.LLMError):
        agent.ask_llm([])
    assert len(sent) == 2


def test_exam_survives_failures_and_stops_at_the_daily_limit(predictor, monkeypatch):
    from src.assistant import evaluate

    outcomes = iter([agent.LLMError("down"), None, agent.LimitReached("limit")])

    def reply(*args):
        outcome = next(outcomes)
        if outcome:
            raise outcome
        return {"answer": "TWR005", "tools_used": ["tower_report"], "sources": []}

    monkeypatch.setattr(agent, "answer_with_llm", reply)
    rows = evaluate.take_exam(predictor, use_llm=True)
    score = evaluate.summary(rows)
    assert len(rows) == 2
    assert (score["answered"], score["failed_requests"]) == (1, 1)


def test_exam_stops_at_once_when_the_model_is_gone(predictor, monkeypatch):
    from src.assistant import evaluate

    sent = []

    def gone(url, **options):
        sent.append(url)
        return httpx.Response(404, json={"error": "Not found for account"},
                              request=httpx.Request("POST", url))

    use_fake_llm(monkeypatch, [])
    monkeypatch.setattr(agent.httpx, "post", gone)
    assert evaluate.take_exam(predictor, use_llm=True) == []
    assert len(sent) == 1
    assert evaluate.summary([]) is None
