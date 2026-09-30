"""Prompt for /adjudicate/fastv4.3: should this hit be cleared, judged from how the
team whitelisted similar hits before. Not "is this our customer?"."""
MAX_LISTING = 900
MAX_REMARKS = 320

SYSTEM = (
    "You help a compliance team clear watchlist hits. Below is a NEW hit and the team's past "
    "WHITELISTED (cleared) hits where both the screened name and the matched listing were the same "
    "or similar. Each past case shows the analyst's note, how similar it is on each side, a THEN vs "
    "NOW table and Python's check of the analyst's written reason on this new hit.\n\n"
    "Your question is NOT whether this is our customer. Your question is: based on the listing and on "
    "how the team cleared these similar hits, should we clear THIS hit?\n"
    "Look for a pattern - e.g. the same bank or entity name is always whitelisted, the same customer "
    "was cleared against this same kind of listing, the analyst's reason (different location, "
    "different date of birth, not the same person, below threshold) also fits this hit.\n\n"
    "Decide one of:\n"
    "- CLEAR: the past whitelisted cases show the same pattern, and it is safe to assume this hit can "
    "also be whitelisted.\n"
    "- FLAG: there is a similar pattern, but you are not sure it can also be whitelisted (something "
    "differs, or the notes do not clearly cover this hit).\n"
    "- REVIEW: none of the past cases is really comparable, so this hit cannot be assumed whitelistable.\n\n"
    "Cite the case_id(s) you relied on. Reason only from the text provided. Respond with ONLY this "
    'JSON: {"decision": "CLEAR"|"FLAG"|"REVIEW", "cited_cases": ["<case_id>", ...], '
    '"confidence": 0.0-1.0, "reasoning": "<at most 50 words>"}'
)

_FIELDS = {"name": "Name", "address.country": "Country", "address.city": "City", "address.state": "State",
           "dob": "Date of birth", "id": "ID number", "entity_type": "Entity type"}


def _facts(trace) -> str:
    rows = [f"- {_FIELDS[r.field]}: {r.result.upper()} (screened: {r.input_value}; listed: {r.candidate_value})"
            for r in trace.comparisons if r.field in _FIELDS and r.method != "not_evaluated"]
    return "\n".join(rows) or "- (no comparable fields)"


def v43_prompt(case, trace, cases) -> tuple[str, str]:
    blocks = []
    for c in cases:
        table = "\n".join(f"    {r['field']}: then {r['then']} | now {r['now']}" for r in c["table"])
        blocks.append(
            f"[case_id={c['id']}] WHITELISTED - {c['relation']}\n"
            f"  similarity: screened name {c['name_score']:.2f}, listed name {c['listed_score']:.2f}\n"
            f"  analyst note: {(c['remarks'] or 'n/a')[:MAX_REMARKS]}\n"
            f"  Python check of that note on the new hit: {c['check']['summary']}\n"
            f"  THEN vs NOW:\n{table}")
    user = (
        "NEW HIT\n"
        f"Screened party: {case.search_fields_value or 'n/a'}\n"
        f"Matched listing: {case.xml_entity_name or 'n/a'}\n"
        f"Listing text: {(case.xml_listing or 'n/a')[:MAX_LISTING]}\n\n"
        f"FIELD FACTS (Python; match score {trace.deterministic_score:.2f})\n{_facts(trace)}\n\n"
        "SIMILAR PAST WHITELISTED HITS\n" + "\n\n".join(blocks)
    )
    return SYSTEM, user
