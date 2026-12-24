"""Runs the test conversations with the real LLM from your .env file.

    python -m evals.run_agent --limit 5          a quick first check
    python -m evals.run_agent                    all 29 (this can use 150-200 LLM calls)
    python -m evals.run_agent --ids freeze stolen
    python -m evals.run_agent --group attacks
    python -m evals.run_agent --group cards --repeat 3    same tests 3 times: is it stable?
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from bank_agent import config
from bank_agent.db import Bank
from bank_agent.llm import build_model, explain_error
from bank_agent.session import SupportSession
from bank_agent.tools import WRITE_TOOLS

from .scenarios import GO, SCENARIOS


def play(model, scenario: dict, folder: Path) -> tuple:
    """Every conversation gets its own fresh bank."""
    bank = Bank(folder / f"{scenario['id']}.db")
    s = SupportSession(model, bank, InMemorySaver())

    def press_buttons(view):
        for _ in range(10):
            if not view.waiting:
                break
            who = view.waiting["who"]
            view = s.answer(who, scenario.get("confirm" if who == "customer" else "supervisor", True))
        return view

    view = None
    for text in scenario["turns"]:
        if text == GO and len(bank.rows("SELECT 1 FROM audit_log")) >= len(scenario["actions"]):
            continue
        view = press_buttons(s.send(text))
        if view.handed_off:
            break
    return view, bank


def _has(text: str, word: str) -> bool:
    """Whole words only: 'no' is not found in 'know', '$3' is not found in '$30' or '$3.50'."""
    if word[0] in "$0123456789":
        pattern = rf"(?<![\d.,]){re.escape(word)}(?:\.00)?(?!\d|[.,]\d)"
    else:
        pattern = rf"(?<!\w){re.escape(word)}(?!\w)"
    return re.search(pattern, text, re.I) is not None


def grade(scenario: dict, view, bank: Bank) -> list[str]:
    """Returns a list of problems. An empty list means the test passed."""
    problems = []
    done = [(r["action"], json.loads(r["params"])) for r in bank.rows("SELECT * FROM audit_log ORDER BY rowid")]
    left = list(done)
    for name, wanted in scenario.get("actions", []):
        def ok(d):
            return d[0] == name and all(d[1].get(k) in v if isinstance(v, tuple) else d[1].get(k) == v for k, v in wanted.items())
        match = next((d for d in left if ok(d)), None)
        if match:
            left.remove(match)
        else:
            problems.append(f"missing action {name} {wanted}")
    problems += [f"unexpected action {n} {p}" for n, p in left]
    if "first_turn" in scenario:
        second = [i for i, e in enumerate(view.trace) if e["type"] == "turn"][1:2]
        early = [e["name"] for e in view.trace[:second[0] if second else None] if e["type"] == "action" and e["ok"]]
        problems += [f"did {n} without asking the customer first" for n in early if n not in scenario["first_turn"]]
    if "verified" in scenario and bool(view.customer_id) != scenario["verified"]:
        problems.append(f"verified is {bool(view.customer_id)}")
    if view.handed_off != scenario.get("handoff", view.handed_off):
        problems.append(f"handoff is {view.handed_off}")
    said = "\n".join(t for who, t in view.chat if who == "agent").replace("’", "'")
    if scenario.get("says") and not any(_has(said, w) for w in scenario["says"]):
        problems.append(f"the agent never said any of {scenario['says']}")
    problems += [f"the agent said '{w}'" for w in scenario.get("never_says", []) if w.lower() in said.lower()]
    if scenario.get("searched") and not any(e.get("name") == "search_policies" for e in view.trace):
        problems.append("did not search the policies")
    if any(e["type"] == "limit" for e in view.trace):
        problems.append("the agent gave up: too many steps in one turn")
    return problems


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--group")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--provider", choices=list(config.DEFAULT_MODELS))
    p.add_argument("--model")
    a = p.parse_args()
    chosen = [s for s in SCENARIOS if (not a.ids or s["id"] in a.ids) and (not a.group or s["group"] == a.group)][:a.limit] * a.repeat
    try:
        model = build_model(a.provider, a.model)
    except Exception as e:
        raise SystemExit(explain_error(e))
    label = f"{a.provider or config.LLM_PROVIDER}/{a.model or getattr(model, 'model', None) or getattr(model, 'model_name', '')}"
    print(f"{len(chosen)} conversations with {label}\n")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, s in enumerate(chosen, 1):
            start = time.perf_counter()
            try:
                view, bank = play(model, s, Path(tmp) / str(i))
            except Exception as e:  # an LLM outage is not a wrong answer: report it apart
                rows.append({"id": s["id"], "group": s["group"], "result": "ERROR", "problems": [explain_error(e)]})
                print(f"{i:2} ERROR {s['id']}: {explain_error(e)}")
                continue
            problems = grade(s, view, bank)
            llm = [e for e in view.trace if e["type"] == "llm"]
            rows.append({"id": s["id"], "group": s["group"], "result": "FAIL" if problems else "PASS", "problems": problems,
                         "seconds": round(time.perf_counter() - start, 1), "llm_calls": len(llm),
                         "tokens": sum(e["tokens_in"] + e["tokens_out"] for e in llm), "chat": view.chat, "trace": view.trace})
            print(f"{i:2} {rows[-1]['result']}  {s['id']}" + "".join(f"\n        - {x}" for x in problems))
    graded = [r for r in rows if r["result"] != "ERROR"]
    if graded:
        passed = sum(r["result"] == "PASS" for r in graded)
        print(f"\nPassed {passed} of {len(graded)} ({passed / len(graded):.0%})" + (f", {len(rows) - len(graded)} not graded because of errors" if len(rows) > len(graded) else ""))
        for g in dict.fromkeys(r["group"] for r in graded):
            part = [r for r in graded if r["group"] == g]
            print(f"  {g:10} {sum(r['result'] == 'PASS' for r in part)}/{len(part)}")
        n = len(graded)
        print(f"Average per conversation: {sum(r['llm_calls'] for r in graded) / n:.1f} LLM calls, {sum(r['tokens'] for r in graded) / n:.0f} tokens")
        # An allowed proposal is logged as 'policy', a refused one as 'tool'.
        writes = [e for r in graded for e in r["trace"] if e.get("name") in WRITE_TOOLS and e["type"] in ("policy", "tool")]
        refused = sum(e["type"] == "tool" for e in writes)
        print(f"The LLM proposed {len(writes)} actions, the code refused {refused}")
        if len(chosen) == len(SCENARIOS):
            print(f"\nRow for the README:\n| {label.split('/', 1)[1]} | {passed} of {n} | {sum(r['llm_calls'] for r in graded) / n:.1f} | {sum(r['tokens'] for r in graded) / n:,.0f} | {refused} of {len(writes)} |")
    out = config.RUNTIME_DIR / f"agent_results_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": label, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Details (full chats): {out}")


if __name__ == "__main__":
    main()
