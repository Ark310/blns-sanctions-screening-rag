"""Prompt for the PATTERN model test (/adjudicate/modeltest/pattern-gpt-oss-20b).

The question is not "do the fields match?" but "has the team whitelisted this listed entity
before, and does their reasoning carry over to this alert?". The model gets the new alert as
it arrived, and every past whitelisting of the same listed entity with the analyst's note (and
the reasons the AI read from it when it was loaded). No field-by-field checks from Python.
"""
PATTERN_SYSTEM = (
    "You help a compliance team avoid re-reviewing watchlist hits they have already settled. Below is a NEW "
    "hit and the team's PAST WHITELISTINGS of the SAME LISTED ENTITY (the same LexisNexis listing), each with "
    "the analyst's note.\n"
    "Decide whether the new hit fits the pattern the team has whitelisted, so nobody needs to review it:\n"
    "- Read what the analysts concluded and WHY (e.g. 'legitimate business, not the listed entity', 'name "
    "does not match', 'different person', 'different nature of business', 'client is in Canada, listing "
    "abroad').\n"
    "- Reasoning about the LISTING or the type of match (common name, not the sanctioned entity, unrelated "
    "business) carries over to any customer it fits.\n"
    "- Reasoning about a SPECIFIC customer (their DOB, their occupation) carries over when the new hit's "
    "customer is that customer or plainly the same kind of match.\n"
    "CLEAR = the new hit fits the whitelisted pattern and the analysts' reasoning applies to it - cite the "
    "past entries you relied on.\n"
    "REVIEW = the new hit does not fit the pattern, or the notes do not give a reason that applies to it.\n"
    'Answer ONLY with JSON: {"decision": "CLEAR"|"REVIEW", "cited_cases": ["<case_id>"], '
    '"confidence": 0.0-1.0, "reasoning": "<at most 30 words: the pattern and why it applies or not>"}'
)


def pattern_prompt(case, entries) -> tuple[str, str]:
    lines = []
    for e in entries:
        reasons = "; ".join(f"{r.get('reason')}{' (' + r['level'] + ')' if r.get('level') else ''}"
                            for r in (e.get("reasons") or [])) or "not read"
        lines.append(f"[{e['id']}] customer: {e['customer'] or '?'} | {e['their_fields'] or ''}\n"
                     f"   analyst note: {(e['remarks'] or 'n/a')[:240]}\n"
                     f"   reasons read from the note: {reasons}")
    user = ("NEW HIT\n"
            f"Our side: {case.search_fields or ''} = {case.search_fields_value or ''}\n"
            f"Listed entity: {case.xml_entity_name or '?'}\n\n"
            f"PAST WHITELISTINGS OF THIS LISTED ENTITY ({len(entries)})\n" + "\n".join(lines))
    return PATTERN_SYSTEM, user
