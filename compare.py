"""Standalone A-vs-B comparison for the two adjudication endpoints.

NOT part of the serving app. Feed it cases (paste mode or auto mode); it compares
/adjudicate (A) vs /adjudicate/hybrid (B), scores each against the historical
analyst verdict where available, and prints a verdict plus a "needs human review"
list. Input/output data files are gitignored and stay local (they contain case
data — the app itself never logs). Code only is committed.
"""
import argparse
import json

from app.prompt_config import load_hybrid_prompt_config
from evaluate import expected_disposition
from ingest.verdict import extract_verdict
from ingest.parse import normalize_text


def load_prompts(path: str | None) -> dict:
    """Load a hybrid prompt-override set for auto mode (validated, safe)."""
    return load_hybrid_prompt_config(path) if path else {}


def _risk_cat(resp: dict):
    r = resp.get("risk")
    return (r or {}).get("category")


def compare_pair(resp_a: dict, resp_b: dict, expected: str | None) -> dict:
    da, db = resp_a.get("disposition"), resp_b.get("disposition")
    diverged = []
    if da != db:
        diverged.append("disposition")
    if _risk_cat(resp_a) != _risk_cat(resp_b):
        diverged.append("risk_category")
    if abs((resp_a.get("confidence") or 0) - (resp_b.get("confidence") or 0)) >= 0.25:
        diverged.append("confidence")
    agree = da == db
    a_correct = (da == expected) if expected else None
    b_correct = (db == expected) if expected else None
    needs_review = (not agree) and (expected is None)
    return {
        "id": resp_a.get("id") or resp_b.get("id"),
        "a_disposition": da, "b_disposition": db, "agree": agree,
        "diverged_fields": diverged, "expected": expected,
        "a_correct": a_correct, "b_correct": b_correct, "needs_review": needs_review,
    }


def verdict(records: list[dict]) -> dict:
    n = len(records)
    a_correct = sum(1 for r in records if r["a_correct"])
    b_correct = sum(1 for r in records if r["b_correct"])
    agree_count = sum(1 for r in records if r["agree"])
    divergences = [r["id"] for r in records if not r["agree"]]
    needs_review = [r["id"] for r in records if r["needs_review"]]
    scored = [r for r in records if r["expected"] is not None]
    if not scored:
        winner = "insufficient"
    elif a_correct > b_correct:
        winner = "A"
    elif b_correct > a_correct:
        winner = "B"
    else:
        winner = "tie"
    summary = (f"{n} cases: A correct {a_correct}, B correct {b_correct}, "
               f"agreed {agree_count}, diverged {len(divergences)}, "
               f"needs-review {len(needs_review)}. Winner: {winner}.")
    return {"n": n, "a_correct": a_correct, "b_correct": b_correct,
            "agree_count": agree_count, "divergences": divergences,
            "needs_review": needs_review, "winner": winner, "summary": summary}


def _expected_from_case(case: dict) -> str | None:
    remarks = normalize_text(case.get("remarks") or case.get("REMARKS") or "")
    if not remarks:
        return None
    label = extract_verdict(remarks).label
    return expected_disposition(label)


def _load_paste(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare /adjudicate (A) vs /adjudicate/hybrid (B).")
    parser.add_argument("--input", help="JSONL: {case, response_a, response_b, [expected]} per line (paste mode)")
    parser.add_argument("--cases", help="xlsx of cases to send to both endpoints (auto mode)")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API base url (auto mode)")
    parser.add_argument("--prompts", help="JSON prompt-override file to send to /adjudicate/hybrid (auto mode)")
    parser.add_argument("--report", default="compare_data/report.json", help="output report (gitignored)")
    args = parser.parse_args()

    records = []
    if args.input:
        for row in _load_paste(args.input):
            expected = row.get("expected") or _expected_from_case(row.get("case", {}))
            records.append(compare_pair(row["response_a"], row["response_b"], expected))
    elif args.cases:
        import httpx
        from ingest.ingest import load_rows, _parse_id
        from app.api import row_to_caseinput
        prompts = load_prompts(args.prompts)
        for r in load_rows(args.cases):
            if _parse_id(r.get("ID")) is None:
                continue
            case = row_to_caseinput(r).model_dump()
            a = httpx.post(f"{args.url}/adjudicate", json=case, timeout=300).json()
            b = httpx.post(f"{args.url}/adjudicate/hybrid",
                           json={"case": case, "prompts": prompts}, timeout=300).json()
            expected = _expected_from_case({"REMARKS": r.get("REMARKS")})
            records.append(compare_pair(a, b, expected))
    else:
        parser.error("provide --input (paste mode) or --cases (auto mode)")

    v = verdict(records)
    print(v["summary"])
    print("Divergences:", v["divergences"])
    print("Needs human review:", v["needs_review"])
    import os
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"verdict": v, "records": records}, f, indent=2)
    print(f"Report written to {args.report} (gitignored)")


if __name__ == "__main__":
    main()
