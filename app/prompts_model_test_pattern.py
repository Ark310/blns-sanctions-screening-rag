"""Prompt for the PATTERN model test (/adjudicate/modeltest/pattern-gpt-oss-20b).

Python has picked the whitelisted alerts whose entity name is 90%+ similar. The model compares the
new alert's RAW XML_LISTING with each whitelisted alert's RAW XML_LISTING, reads the analysts' notes,
and decides whether the new hit fits what the team already whitelisted.
"""
MAX_LISTING = 900          # characters of each raw listing shown
MAX_NOTE = 240

PATTERN_SYSTEM = (
    "A watchlist hit came in. Below are past hits on the same or a very similar listed entity that the team "
    "WHITELISTED, each with its raw LexisNexis listing (XML_LISTING) and the analyst's note.\n"
    "1. Compare the new hit's XML_LISTING with each whitelisted XML_LISTING: is it the same listed entity "
    "(same person or company - not just a shared name)?\n"
    "2. Read the analysts' notes: does their reason for whitelisting also apply to the new hit's customer?\n"
    "CLEAR = same listed entity as a whitelisted hit AND the analyst's reasoning applies - nobody needs to "
    "review it; cite those hits. REVIEW = a different listed entity, or the reasoning does not apply.\n"
    'JSON only: {"decision": "CLEAR"|"REVIEW", "cited_cases": ["<id>"], "confidence": 0.0-1.0, '
    '"reasoning": "<max 25 words>"}'
)


def _flat(text, n):
    return " ".join(str(text or "").split())[:n]


def pattern_prompt(case, groups) -> tuple[str, str]:
    """groups: whitelisted alerts with the same listing + note merged (ids = every alert in the group)."""
    blocks = []
    for g in groups:
        ids = g.get("ids") or [g["id"]]
        times = f" (x{len(ids)})" if len(ids) > 1 else ""
        blocks.append(f"[{ids[0]}]{times} entity name {g['score']:.0%} | customer then: {g['their_fields'] or '?'}\n"
                      f"   XML_LISTING: {_flat(g['listing'], MAX_LISTING)}\n"
                      f"   analyst note: \"{_flat(g['remarks'], MAX_NOTE) or 'n/a'}\"")
    user = (f"NEW HIT\n   our side: {case.search_fields_value or ''}\n"
            f"   XML_LISTING: {_flat(case.xml_listing, MAX_LISTING)}\n\n"
            "WHITELISTED BEFORE\n" + "\n".join(blocks))
    return PATTERN_SYSTEM, user
