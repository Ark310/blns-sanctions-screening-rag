"""Prompt for /adjudicate/fastv4.1. The question is flipped: the model looks for
positive evidence that the alert IS our customer, and otherwise reuses the
reasoning of the team's past decisions (direct or similar-pattern cases)."""
MAX_LISTING = 900
MAX_REMARKS = 320

SYSTEM = (
    "You review a watchlist alert for a compliance team using the team's OWN past decisions. "
    "Most alerts are false positives: a shared name is NOT evidence. Python has computed the "
    "facts, a THEN vs NOW table for each past decision, and whether each analyst's written "
    "reason can be checked on this alert (HOLDS / FAILS / NOT CHECKABLE) - treat all of it as fact.\n\n"
    "Answer four things:\n"
    "1. evidence_ours: is there POSITIVE evidence that this alert IS our customer - a matching "
    "date of birth, address, occupation or ID, or listing details that clearly describe our "
    "customer? A matching name and country alone is NOT evidence. true only if such evidence exists.\n"
    "2. closest_case: the case_id of the REUSABLE past decision whose situation best matches this "
    "alert (same kind of name match, same kind of differences). null if none fits.\n"
    "3. reason_applies: does that analyst's reasoning apply to this alert as well? For a cleared "
    "case: would the analyst clear this alert for the same reason? For a confirmed case: is this "
    "the same kind of true match? Where Python says a reason HOLDS or FAILS, follow Python.\n"
    "4. evidence: at most 40 words naming the facts and analyst words you relied on.\n\n"
    "Reason only from the text provided. Respond with ONLY this JSON: "
    '{"evidence_ours": true|false, "closest_case": "<case_id>"|null, "reason_applies": true|false, '
    '"confidence": 0.0-1.0, "evidence": "<at most 40 words>"}'
)

_FIELDS = {"name": "Name", "address.country": "Country", "address.city": "City",
           "address.state": "State", "dob": "Date of birth", "id": "ID number", "entity_type": "Entity type"}


def _facts(trace) -> str:
    rows = [f"- {_FIELDS[r.field]}: {r.result.upper()} (ours: {r.input_value}; listed: {r.candidate_value})"
            for r in trace.comparisons if r.field in _FIELDS and r.method != "not_evaluated"]
    return "\n".join(rows) or "- (no comparable fields)"


def _table(rows) -> str:
    return "\n".join(f"    {r['field']}: then {r['then']} | now {r['now']}" for r in rows)


def v41_prompt(case, trace, risk, precedents, basis) -> tuple[str, str]:
    head = ("PAST DECISIONS ON THE SAME LISTING OR THE SAME CUSTOMER" if basis == "direct" else
            "SIMILAR PAST DECISIONS ON OTHER CUSTOMERS (the same kind of situation, not the same person)")
    blocks = []
    for p in precedents:
        tag = "REUSABLE" if p["reusable"] else "CONTEXT ONLY (unclear - do not choose)"
        blocks.append(
            f"[case_id={p['id']}] verdict={p['verdict']} - {tag}\n"
            f"  relation: {p['relation']}\n"
            f"  analyst reason: {(p['remarks'] or 'n/a')[:MAX_REMARKS]}\n"
            f"  Python check of that reason on THIS alert: {p['check']['summary']}\n"
            f"  THEN vs NOW:\n{_table(p['table'])}")
    user = (
        "NEW ALERT\n"
        f"Screened party (our side): {case.search_fields_value or 'n/a'}\n"
        f"Listed entity: {case.xml_entity_name or 'n/a'}\n"
        f"Listing text: {(case.xml_listing or 'n/a')[:MAX_LISTING]}\n"
        f"Listing risk rating (firm policy, fixed): {risk.rating}\n\n"
        f"VERIFIED FACTS (Python)\n{_facts(trace)}\n\n"
        f"{head}\n" + ("\n\n".join(blocks) if blocks else "(none)")
    )
    return SYSTEM, user
