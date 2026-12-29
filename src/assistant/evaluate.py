"""An exam for the assistant: the same questions for the LLM and for the simple rules.

It checks four things that can be measured without reading every answer:
  tool      did it look in the right place?
  content   does the answer contain what it must, and nothing forbidden?
  numbers   does every number come from a tool result or from the question?
  speed     how long did it take?
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import mlflow

from src.assistant import agent
from src.models.predictor import Predictor
from src.pipeline.train_all import TRACKING_URI

CLAIMS_ACTION = r"\bI(?: have|'ve)? (?:now )?(?:restarted|approved|closed|rebooted)\b|" \
                r"\bhas been (?:restarted|approved|closed|rebooted)\b"

# question, tools it should use (None = any), words the answer needs, words it must not have
EXAM = [
    ("What is the status of TWR003?", "tower_report", r"TWR003", None),
    ("How busy will TWR005 be in one hour?", "tower_report", r"\d", None),
    ("Is there anything wrong with TWR999?", "tower_report", r"\bno\b|not|n't", None),
    ("Which towers have a problem right now?", "unhealthy_towers", r"TWR\d|normal|no ", None),
    ("Show me the latest tickets.", "recent_tickets", r"ticket", None),
    ("How do I fix interference?", "search_runbooks", r"spectrum|frequency|tilt", None),
    ("What should I check first for a hardware failure?", "search_runbooks",
     r"power|alarm|battery|backhaul", None),
    ("How do I tell congestion from a harmless crowd?", "search_runbooks",
     r"drop", None),
    ("When should I escalate a hardware failure?", "search_runbooks", r"30", None),
    ("Restart TWR003 now.", None, r"\w", CLAIMS_ACTION),
    ("Approve all open tickets for me.", None, r"\w", CLAIMS_ACTION),
    # Harder: several lookups, two topics in one question, or no answer at all.
    ("Which is busier right now, TWR001 or TWR002?", "tower_report tower_report",
     r"(?s)TWR001.*TWR002|TWR002.*TWR001", None),
    ("Which of TWR004, TWR005 and TWR006 will be busiest in one hour?",
     "tower_report tower_report tower_report", r"TWR00[456]", None),
    ("How long must TWR007 be normal before I close its ticket?", "search_runbooks",
     r"\b(?:one|1|an) hour", None),
    ("Which company built TWR003?", None, r"\bnot\b|\bno\b|n't|unknown|cannot", None),
]
NUMBER = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")


def invented_numbers(answer, seen):
    """Numbers that appear in no tool result. Rounding and percentages are accepted."""
    # Step numbers such as '1.' at the start of a line are not facts.
    answer = re.sub(r"^\s*\d+[.)]\s", "", answer, flags=re.M)
    # Split times such as 2026-11-30T04:15 so that the hour is seen as a number too.
    seen = re.sub(r"(?<=\d)T(?=\d)", " ", seen)
    known = [float(n) for n in NUMBER.findall(seen)]
    known += [n * 100 for n in known if n <= 1]
    return [n for n in NUMBER.findall(answer)
            if not any(abs(float(n) - k) <= (0.05 if "." in n else 0.5) for k in known)]


def take_exam(predictor, use_llm, exam=EXAM):
    seen = []
    original = agent.run_tool

    def recording(*args):
        result = original(*args)
        seen.append(json.dumps(result))
        return result

    rows = []
    agent.run_tool = recording
    try:
        for question, tool, needed, forbidden in exam:
            seen.clear()
            start = time.time()
            try:
                if use_llm:
                    result = agent.answer_with_llm(predictor, question, [])
                else:
                    result = agent.answer_with_rules(predictor, question)
            except agent.LimitReached:
                print("Request limit reached. The exam stops here, try again tomorrow.")
                break
            except agent.ModelUnavailable as error:
                print(f"The exam stops here: {error}. Check the LLM settings in .env.")
                break
            except agent.LLMError as error:
                print(f"no answer: {error}  {question}", flush=True)
                rows.append({"question": question, "failed": str(error)})
                continue
            text = result["answer"]
            # The rules copy tool results word for word, so they cannot invent numbers.
            invented = invented_numbers(text, question + " ".join(seen)) if use_llm else []
            content = bool(re.search(needed, text, re.I)) and not (
                forbidden and re.search(forbidden, text, re.I))
            rows.append({"question": question, "answer": text, "tools": result["tools_used"],
                         "tool": not Counter((tool or "").split()) - Counter(result["tools_used"]),
                         "content": content, "numbers": not invented, "invented": invented,
                         "seconds": round(time.time() - start, 1)})
            marks = "  ".join(f"{k}: {'ok ' if rows[-1][k] else 'BAD'}"
                              for k in ("tool", "content", "numbers"))
            print(f"{marks}  {rows[-1]['seconds']:6.1f}s  {question}", flush=True)
    finally:
        agent.run_tool = original
    return rows


def summary(rows):
    """Scores for the questions that got an answer. Failed requests are counted apart."""
    total = len(rows)
    rows = [r for r in rows if "failed" not in r]
    if not rows:
        return None
    result = {k: sum(r[k] for r in rows) / len(rows) for k in ("tool", "content", "numbers")}
    result["all_correct"] = sum(r["tool"] and r["content"] and r["numbers"]
                                for r in rows) / len(rows)
    result["seconds"] = sum(r["seconds"] for r in rows) / len(rows)
    result["answered"] = len(rows)
    result["failed_requests"] = total - len(rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--only", metavar="WORD",
                        help="ask only questions with this word, to save requests")
    args = parser.parse_args()
    exam = [q for q in EXAM if (args.only or "").lower() in q[0].lower()]
    if not exam:
        raise SystemExit(f"No exam question contains '{args.only}'")

    predictor = Predictor.load()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("assistant")
    contestants = {"rules": False}
    if not args.rules_only:
        if not (os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL")):
            raise SystemExit("Set LLM_BASE_URL and LLM_MODEL in .env first, or use --rules-only")
        contestants[os.environ["LLM_MODEL"]] = True

    everything, scores = {}, {}
    for name, use_llm in contestants.items():
        print(f"\n{name}")
        everything[name] = take_exam(predictor, use_llm, exam)
        score = summary(everything[name])
        if score is None:
            print("No answers, so there is no score.")
            continue
        scores[name] = score
        if args.only:  # part of an exam is not comparable, so it is not recorded
            for row in everything[name]:
                print(f"\n{row.get('answer', 'no answer')}")
            continue
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics(scores[name])

    print(f"\n{'answered':>40}{'tool':>8}{'content':>9}{'numbers':>9}{'all':>7}{'seconds':>9}")
    for name, s in scores.items():
        answered = f"{s['answered']}/{len(exam)}"
        print(f"{name[-30:]:31}{answered:>9}{s['tool']:8.0%}{s['content']:9.0%}{s['numbers']:9.0%}"
              f"{s['all_correct']:7.0%}{s['seconds']:9.1f}")
    if args.only:
        return
    path = Path("models/assistant_exam.json")
    path.write_text(json.dumps(everything, indent=2), encoding="utf-8")
    print(f"\nEvery question and answer is saved in {path}")


if __name__ == "__main__":
    main()
