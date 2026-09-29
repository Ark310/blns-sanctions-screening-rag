"""Prompt for the precedent path of /adjudicate/fastv4.

The model is shown the past analyst decisions on the SAME listing or the SAME
customer, each with the analyst's own words and a THEN vs NOW field table computed
in Python. It answers: which past decision fits this alert, and does the analyst's
reason still hold. It never picks the disposition; Python applies the policy.
"""
MAX_LISTING = 900
MAX_REMARKS = 320

SYSTEM = (
    "You review a watchlist alert for a compliance team using the team's OWN past decisions. "
    "Below are past alerts raised against the SAME LexisNexis listing or for the SAME customer, "
    "each with the analyst's verdict and reason, and a THEN vs NOW table computed by Python "
    "(treat the table as fact).\n\n"
    "Answer three things:\n"
    "1. closest_case: the case_id of the past decision whose situation best matches this alert "
    "(same customer and/or same listing, same kind of facts). Choose only a case marked "
    "REUSABLE. null if none of them is relevant.\n"
    "2. reason_applies: does that analyst's reasoning still hold now?\n"
    "   - For a CLEARED case (e.g. 'different location', 'different name', 'not our person'): "
    "true if the same grounds for clearing still hold today (e.g. the locations still differ); "
    "false if they no longer hold (e.g. the location now matches, or new facts point to our customer).\n"
    "   - For a CONFIRMED case (likely_match / pep): true if this still looks like the same person "
    "and situation.\n"
    "3. evidence: at most 40 words naming the specific analyst words and THEN/NOW fields you relied on.\n\n"
    "Reason only from the text provided. Respond with ONLY this JSON: "
    '{"closest_case": "<case_id>"|null, "reason_applies": true|false, '
    '"confidence": 0.0-1.0, "evidence": "<at most 40 words>"}'
)


def _table(rows) -> str:
    return "\n".join(f"    {r['field']}: then {r['then']} | now {r['now']}"
                     f"{'  (changed)' if r['changed'] else ''}" for r in rows)


def v4_prompt(case, risk, precedents) -> tuple[str, str]:
    """precedents: dicts with id, verdict, reusable, relation, date, remarks, table."""
    blocks = []
    for p in precedents:
        tag = "REUSABLE" if p["reusable"] else "CONTEXT ONLY (unclear - do not choose)"
        blocks.append(
            f"[case_id={p['id']}] verdict={p['verdict']} - {tag}\n"
            f"  relation: {p['relation']}; date: {p['date'] or 'n/a'}\n"
            f"  analyst reason: {(p['remarks'] or 'n/a')[:MAX_REMARKS]}\n"
            f"  THEN vs NOW:\n{_table(p['table'])}")
    user = (
        "NEW ALERT\n"
        f"Screened party (our side): {case.search_fields_value or 'n/a'}\n"
        f"Listed entity: {case.xml_entity_name or 'n/a'}\n"
        f"Listing text: {(case.xml_listing or 'n/a')[:MAX_LISTING]}\n"
        f"Listing risk rating (firm policy, fixed): {risk.rating} - {risk.summary()}\n\n"
        "PAST DECISIONS ON THE SAME LISTING OR THE SAME CUSTOMER\n" + "\n\n".join(blocks)
    )
    return SYSTEM, user
