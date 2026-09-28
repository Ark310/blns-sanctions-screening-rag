"""Prompt for the single LLM call of /adjudicate/fastv3.

Python has already verified the field facts, looked up this person's history and
taken the risk rating from the policy table. The model is asked two questions only:
is it the same entity, and is it the same situation as a previously-cleared case.
It never classifies risk and never picks the disposition.
"""
from models.adjudication import ComparisonTrace

MAX_LISTING = 1200
MAX_CASE = 350
MAX_REMARKS = 220

_FIELD_LABELS = {
    "name": "Name", "alias": "Alias", "entity_type": "Entity type", "address.country": "Country",
    "address.state": "State", "address.city": "City", "dob": "Date of birth", "id": "ID number",
}

SYSTEM = (
    "You review a watchlist alert for a compliance team. Python has ALREADY verified the "
    "field-by-field facts, looked up this person's past alerts, and set the listing's risk "
    "rating from the firm's policy. Treat all of that as fact; do not re-derive or dispute it.\n\n"
    "Answer exactly two questions:\n"
    "1. same_entity: is the screened party the same real-world person or organisation as the "
    "listed one? Weigh names, entity type, locations, dates and the listing text together. An "
    "identical name is not enough if locations, dates or the kind of entity clearly differ.\n"
    "2. same_situation_as: is this alert the SAME SITUATION as one of the PREVIOUSLY CLEARED "
    "cases listed below - the same party against the same kind of listing, where the analyst's "
    "reason for clearing still applies? Give that case_id. Give null if none fits, or if the "
    "current listing contains something the cleared case did not (a new position, a new charge, "
    "sanctions, a different person).\n\n"
    "Reason only from the text provided. Be brief. Respond with ONLY this JSON: "
    '{"same_entity": true|false, "same_situation_as": "<case_id>"|null, '
    '"confidence": 0.0-1.0, "reason": "<at most 30 words>"}'
)


def _facts(trace: ComparisonTrace) -> str:
    lines = []
    for r in trace.comparisons:
        label = _FIELD_LABELS.get(r.field)
        if not label or r.result == "unknown":
            continue                    # absent data is omitted, not reported as a conflict
        lines.append(f"- {label}: {r.result.upper()} (screened: {r.input_value}; listed: {r.candidate_value})")
    return "\n".join(lines) or "- (no comparable fields)"


def v3_prompt(case, trace: ComparisonTrace, risk, policy_outcome: str,
              history, cleared) -> tuple[str, str]:
    """history: every past alert of this same person (any verdict).
    cleared: the most similar previously-CLEARED past alerts (the only valid
    same_situation_as ids)."""
    hist = "\n".join(
        f"- case {r.id}: verdict={r.metadata.get('verdict')}; tags={r.metadata.get('tags') or '-'}; "
        f"analyst: {(r.metadata.get('remarks') or '')[:MAX_REMARKS]}" for r in history
    ) or "- none: this person has no past alerts"
    clr = "\n\n".join(
        f"[case_id={r.id}] verdict={r.metadata.get('verdict')}\n"
        f"  case: {r.document[:MAX_CASE]}\n"
        f"  analyst reason: {(r.metadata.get('remarks') or '')[:MAX_REMARKS]}" for r in cleared
    ) or "(no previously cleared cases found)"
    user = (
        "ALERT\n"
        f"Screened party (our side): {case.search_fields_value or 'n/a'}"
        f"{' | declared type: ' + case.xml_entity_type if case.xml_entity_type else ''}\n"
        f"Listed entity: {case.xml_entity_name or 'n/a'}\n"
        f"Listing text: {(case.xml_listing or 'n/a')[:MAX_LISTING]}\n\n"
        f"VERIFIED FIELD FACTS (Python; match score {trace.deterministic_score:.2f})\n{_facts(trace)}\n\n"
        f"RISK RATING (firm policy - fixed)\n- Rating: {risk.rating}\n- Sources: {risk.summary()}\n"
        f"- Outcome if this is the same entity: {policy_outcome}\n\n"
        f"THIS PERSON'S PAST ALERTS\n{hist}\n\n"
        f"PREVIOUSLY CLEARED CASES MOST LIKE THIS ONE\n{clr}"
    )
    return SYSTEM, user
