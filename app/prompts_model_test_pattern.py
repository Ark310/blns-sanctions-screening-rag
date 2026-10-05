"""Prompt for the PATTERN model test (/adjudicate/modeltest/pattern-gpt-oss-20b).

The question is not "do the fields match?" but "has the team whitelisted this listed entity
before, and does their reasoning carry over to this alert?". The model gets the new alert as
it arrived, and every past whitelisting of the same listed entity with the analyst's note (and
the reasons the AI read from it when it was loaded). No field-by-field checks from Python.
"""
PATTERN_SYSTEM = (
    "The team already whitelisted this LISTED ENTITY for the customers below, with the analysts' notes. Does the "
    "NEW hit fit that whitelisted pattern, so nobody needs to review it? Reasoning about the listing or the kind of "
    "match (not the listed entity, name does not match, unrelated business) carries over to a new customer it "
    "fits; reasoning about one specific customer (their DOB, their job) only to that customer.\n"
    "CLEAR = fits the pattern and the analysts' reasoning applies - cite entries. REVIEW = does not fit.\n"
    'JSON only: {"decision": "CLEAR"|"REVIEW", "cited_cases": ["<id>"], "confidence": 0.0-1.0, '
    '"reasoning": "<max 20 words>"}'
)


def pattern_prompt(case, groups) -> tuple[str, str]:
    """groups: entries with the same customer + note merged (ids = every past alert in the group)."""
    lines = []
    for g in groups:
        ids = g.get("ids") or [g["id"]]
        times = f" (x{len(ids)})" if len(ids) > 1 else ""
        lines.append(f"[{ids[0]}]{times} customer {g['customer'] or '?'} ({g['their_fields'] or ''}): "
                     f"\"{(g['remarks'] or 'n/a')[:200]}\"")
    user = (f"NEW HIT: {case.search_fields_value or ''} | listed entity {case.xml_entity_name or '?'}\n"
            "WHITELISTED BEFORE:\n" + "\n".join(lines))
    return PATTERN_SYSTEM, user
