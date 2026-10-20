# -*- coding: utf-8 -*-
"""The 26-hit test: every hit of a LexisNexis export's NewHits sheet through the full /gateway1
flow (exact repeat -> score -> similar whitelisted cases -> AI review), once with the local
model and once with Groq Qwen, against the whitelisted rows loaded by load_lexis_export.py.

  python run_hits_test.py <file.xlsx> [client_id]   -> validation/hits/{runs.json, report.md}

Both models get the same alerts, the same similar cases and therefore the same prompts (checked
by fingerprint), the same schema and the same Python checks. Groq on the free tier: when its
daily allowance runs out, Groq stops and the report says which hits it did not get to.
Expected decisions, when validation/hits/expected.json exists ({Source_ID: disposition}), are
used to score right and wrong.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

from app import ai_review, gateway1, wl_db
from load_lexis_export import DEFAULT_CLIENT, read_sheet, to_entry
from validate_ai import GroqDailyLimit, groq_chat

OUT = Path(__file__).resolve().parent / "validation" / "hits"
MODELS = ("Local gpt-oss 20B", "Groq qwen3.8-27b")


def _timed(chat, calls, state=None):
    """Wrap a chat function: record each call's info; for Groq, note a daily-limit stop."""
    def wrapped(system, user):
        if state and state.get("capped"):
            raise GroqDailyLimit("Groq daily limit already reached")
        try:
            content, info = chat(system, user)
        except GroqDailyLimit:
            if state is not None:
                state["capped"] = True
            raise
        calls.append(dict(info, prompt_sha=hashlib.sha256(user.encode()).hexdigest()[:12]))
        return content, info
    return wrapped


def run(path, client_id=DEFAULT_CLIENT):
    OUT.mkdir(parents=True, exist_ok=True)
    hits = [to_entry(r, client_id) | {"Analyst_Remarks": None} for r in read_sheet(path, "NewHits")]
    local = ai_review.ollama_chat(ai_review.AIReviewConfig())
    print("warming the local model (not timed) ...")
    local("Reply with {}.", "{}")
    groq, groq_state = groq_chat("groq-qwen"), {}
    results = []
    con = wl_db.connect()
    try:
        for n, hit in enumerate(hits, 1):
            row = dict(Source_ID=hit["Source_ID"], customer=hit["Entity_Name"], country=hit["Entity_Country"])
            for model, chat, state in ((MODELS[0], local, None), (MODELS[1], groq, groq_state)):
                if state is not None and state.get("capped"):
                    row[model] = dict(skipped="Groq daily limit reached")
                    continue
                calls = []
                started = time.time()
                r = gateway1.gateway1(hit, con, chat=_timed(chat, calls, state)).model_dump()
                total = time.time() - started
                ai_s = sum(c.get("total_s") or 0 for c in calls)
                if state is not None and state.get("capped") and r.get("ai_review"):
                    row[model] = dict(skipped="Groq daily limit reached during this hit")
                    continue
                review = r.get("ai_review") or {}
                row[model] = dict(
                    disposition=r["disposition"], rule=r["rule"], score=r["score"], precedent=r["precedent"],
                    candidates=len((r.get("gateway2") or {}).get("candidates") or []),
                    compared=(r.get("gateway2") or {}).get("compared"),
                    seconds=round(total, 2), ai_seconds=round(ai_s, 2), other_seconds=round(total - ai_s, 2),
                    ai_calls=len(calls), output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
                    cost_usd=round(sum(c.get("cost_usd") or 0 for c in calls), 5),
                    prompts=[c["prompt_sha"] for c in calls],
                    reviews=[{k: v for k, v in x.items() if k not in ("prompt",)} for x in review.get("reviews", [])],
                    explanation=r["explanation"])
            results.append(row)
            l, g = row[MODELS[0]], row[MODELS[1]]
            print(f"{n:2}/{len(hits)} {row['Source_ID']}: local {l.get('disposition', l.get('skipped'))} "
                  f"({l.get('seconds')}s) | groq {g.get('disposition', g.get('skipped'))} ({g.get('seconds')}s)")
    finally:
        con.close()
    (OUT / "runs.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    report = make_report(results, groq_state.get("capped"))
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


def make_report(results, capped=False):
    exp_file = OUT / "expected.json"
    expected = json.loads(exp_file.read_text(encoding="utf-8")) if exp_file.exists() else {}
    lines = ["# 26-hit test - local gpt-oss 20B vs Groq qwen3.8-27b (full /gateway1 flow)\n"]
    if capped:
        lines.append("**Groq's free daily allowance ran out during the run** - hits marked `skipped` were not run on Groq.\n")
    same = all(r[MODELS[0]].get("prompts") == r[MODELS[1]].get("prompts")
               for r in results if "prompts" in r[MODELS[0]] and "prompts" in r[MODELS[1]])
    lines.append(f"Identical AI prompts for both models on every hit both ran: {'yes' if same else 'NO'}.\n")
    head = "| # | Hit | Customer | " + (" Expected |" if expected else "") + " Local | Groq Qwen |"
    lines += [head, "|---" * (head.count("|") - 1) + "|"]
    for i, r in enumerate(results, 1):
        cells = []
        for m in MODELS:
            x = r[m]
            if "skipped" in x:
                cells.append("skipped")
                continue
            mark = "" if not expected.get(r["Source_ID"]) else (" ✓" if x["disposition"] == expected[r["Source_ID"]] else " ✗")
            cells.append(f"{x['disposition']}{mark} · {x['rule']} · {x['seconds']}s")
        exp = f" {expected.get(r['Source_ID'], '?')} |" if expected else ""
        lines.append(f"| {i} | {r['Source_ID']} | {str(r['customer'])[:30]} |{exp} {cells[0]} | {cells[1]} |")
    lines += ["", "## Summary\n", "| | Local gpt-oss 20B | Groq qwen3.8-27b |", "|---|---|---|"]

    def stat(label, fn):
        vals = []
        for m in MODELS:
            done = [r[m] for r in results if "skipped" not in r[m]]
            vals.append(fn(done, [r for r in results if "skipped" not in r[m]]) if done else "-")
        lines.append(f"| {label} | {vals[0]} | {vals[1]} |")
    if expected:
        def right(done, rows):
            scored = [(x, r) for x, r in zip(done, rows) if expected.get(r["Source_ID"])]
            return f"{sum(x['disposition'] == expected[r['Source_ID']] for x, r in scored)}/{len(scored)}"
        stat("**Right (vs expected)**", right)
        stat("**False CLEAR (cleared, expected not CLEAR)**", lambda d, rows: str(sum(
            x["disposition"] == "CLEAR" and expected.get(r["Source_ID"]) not in (None, "CLEAR") for x, r in zip(d, rows))))
    stat("Hits run", lambda d, rows: str(len(d)))
    for disp in ("CLEAR", "REVIEW", "FLAG"):
        stat(disp, lambda d, rows, disp=disp: str(sum(x["disposition"] == disp for x in d)))
    stat("Decided by Python (no AI)", lambda d, rows: str(sum(x["ai_calls"] == 0 for x in d)))
    stat("Hits that reached the AI", lambda d, rows: str(sum(x["ai_calls"] > 0 for x in d)))
    stat("AI calls", lambda d, rows: str(sum(x["ai_calls"] for x in d)))
    stat("AI answers Python corrected", lambda d, rows: str(sum(
        1 for x in d for v in x["reviews"] if v.get("ai_decision") and v.get("ai_decision") != v.get("decision"))))
    stat("AI call errors", lambda d, rows: str(sum(1 for x in d for v in x["reviews"] if v.get("error"))))
    stat("Avg time per hit", lambda d, rows: f"{sum(x['seconds'] for x in d) / len(d):.1f}s")
    stat("Avg time per AI call", lambda d, rows: (f"{sum(x['ai_seconds'] for x in d) / max(1, sum(x['ai_calls'] for x in d)):.1f}s"))
    stat("Avg Python + embedding time per hit", lambda d, rows: f"{sum(x['other_seconds'] for x in d) / len(d):.2f}s")
    stat("Total time", lambda d, rows: f"{sum(x['seconds'] for x in d):.0f}s")
    stat("Output tokens", lambda d, rows: str(sum(x["output_tokens"] for x in d)))
    stat("Cost (paid rates)", lambda d, rows: f"${sum(x['cost_usd'] for x in d):.3f}")
    lines += ["", "## Every hit\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"### {i}. {r['Source_ID']} - {r['customer']} ({r['country']})"
                     + (f" - expected {expected[r['Source_ID']]}" if expected.get(r["Source_ID"]) else ""))
        for m in MODELS:
            x = r[m]
            if "skipped" in x:
                lines.append(f"- **{m}**: {x['skipped']}")
                continue
            lines.append(f"- **{m}**: **{x['disposition']}** ({x['rule']}), score {x['score']}, "
                         f"{x['candidates']} similar case(s) of {x['compared']}, {x['seconds']}s "
                         f"(AI {x['ai_seconds']}s in {x['ai_calls']} call(s))")
            for v in x["reviews"]:
                lines.append(f"  - WL {v['previous_case_id']}: AI {v.get('ai_decision')} -> {v['decision']} "
                             f"(conf {v.get('confidence')}): {v.get('reasoning') or v.get('error')}")
                for note in v.get("python_checks", []):
                    lines.append(f"    - Python: {note}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        rows = json.loads((OUT / "runs.json").read_text(encoding="utf-8"))
        rep = make_report(rows, any("skipped" in r[MODELS[1]] for r in rows))
        (OUT / "report.md").write_text(rep, encoding="utf-8")
        print(rep)
    else:
        run(sys.argv[1], *(sys.argv[2:3]))
