from app.prompts import _case_block, _retrieved_block, RISK_CATEGORY_GUIDE, MAX_NOTES
from app.blocking import format_blocking

# ---- Default instructions (the editable part; caller may override) ----
DEFAULT_MATCH = (
    "You are a watchlist/sanctions alert adjudication assistant. Decide whether the "
    "SCREENED PARTY and the MATCHED LISTED ENTITY are genuinely the same real-world "
    "entity. Weigh name similarity, entity type (person vs company), and country/"
    "address consistency. The deterministic blocking checks below are SUPPORTING "
    "signals — weigh them, but you may override a check when the field values clearly "
    "contradict it: the entity_type and name heuristics can misfire on company "
    "abbreviations (e.g. 'S.A.', 'N.V.', 'GmbH') and formatting, so do not treat a "
    "single FAILED entity_type/name check as decisive on its own. A country conflict "
    "is the more reliable negative signal. When unsure, lean toward is_match=true and "
    "let the downstream review handle it, rather than clearing on a weak heuristic. "
    "The vendor score is a weak signal. Reason only from the provided fields and checks."
)
DEFAULT_RISK = (
    "You classify the RISK of a watchlist LISTING, independent of match/precedent — "
    "judge the listing on its own content."
)
DEFAULT_SIMILARITY = (
    "You compare a CURRENT alert against retrieved PAST adjudicated cases. Decide "
    "which past cases are genuinely comparable. Use ONLY the provided case_ids; never "
    "invent one. 'No comparable precedent' is a valid answer."
)
DEFAULT_NO_PRECEDENT = (
    "You produce an ADVISORY disposition for a genuine match with NO comparable "
    "precedent. Do NOT auto-FLAG or auto-CLEAR — recommend REVIEW. Set confidence by "
    "risk severity (high severity -> high-confidence REVIEW). Reason from the provided "
    "fields, blocking checks, and risk."
)
DEFAULT_FINAL = (
    "You produce an ADVISORY disposition for a human analyst using the match "
    "assessment, the GIVEN risk (do not re-derive it), the blocking checks, and the "
    "cited similar PAST decisions. Recommend FLAG, REVIEW, or CLEAR. Cite only "
    "provided case_ids. If all/most cited precedents are likely_not_match, lean "
    "CLEAR/REVIEW over FLAG unless risk severity is High -> then REVIEW. Prefer REVIEW "
    "when evidence is weak or conflicting."
)

# ---- Code-locked JSON contracts (ALWAYS appended; caller cannot remove) ----
CONTRACT_MATCH = (
    ' Respond with ONLY a JSON object: {"level": "High"|"Medium"|"Low", '
    '"is_match": true|false, "agreeing_fields": [..], "differing_fields": [..], '
    '"rationale": "..."}.'
)
CONTRACT_RISK = (
    # The valid category enum is code-locked (part of the schema contract), so a
    # caller instruction override can never drop it and cause an off-taxonomy value.
    " " + RISK_CATEGORY_GUIDE
    + ' Respond with ONLY a JSON object: {"category": exactly one of the categories '
    'listed above, "level": "High"|"Medium"|"Low", "rationale": "..."}.'
)
CONTRACT_SIMILARITY = (
    ' Respond with ONLY a JSON object: {"similar_case_ids": [ids from the list], '
    '"are_any_similar": true|false, "rationale": "..."}.'
)
CONTRACT_DISPOSITION = (
    ' Respond with ONLY a JSON object: {"disposition": "FLAG"|"REVIEW"|"CLEAR", '
    '"confidence": 0.0-1.0, "cited_case_ids": [ids], "rationale": "..."}.'
)


def _sys(instruction: str | None, default: str, contract: str) -> str:
    # Caller-supplied instruction (or default) + the code-locked contract, always.
    return (instruction or default) + contract


def match_quality_h(parsed, blocking, instruction=None):
    system = _sys(instruction, DEFAULT_MATCH, CONTRACT_MATCH)
    user = "Assess this alert:\n\n" + _case_block(parsed) + "\n\n" + format_blocking(blocking)
    return system, user


def risk_classification_h(parsed, blocking, instruction=None):
    system = _sys(instruction, DEFAULT_RISK, CONTRACT_RISK)
    raw = (parsed.listing.get("raw") or "")[:MAX_NOTES]
    user = (
        "Classify the risk of this listing:\n\n" + _case_block(parsed)
        + f"\n\nFull listing text (verbatim): {raw or 'n/a'}"
        + "\n\n" + format_blocking(blocking)
    )
    return system, user


def similarity_judge_h(parsed, retrieved, instruction=None):
    system = _sys(instruction, DEFAULT_SIMILARITY, CONTRACT_SIMILARITY)
    user = "CURRENT ALERT:\n" + _case_block(parsed) + "\n\nRETRIEVED PAST CASES:\n" + _retrieved_block(retrieved)
    return system, user


def no_precedent_disposition_h(parsed, match, risk, blocking, instruction=None):
    system = _sys(instruction, DEFAULT_NO_PRECEDENT, CONTRACT_DISPOSITION)
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH: level={match.level} is_match={match.is_match} rationale={match.rationale}"
        + f"\n\nRISK: category={risk.category} level={risk.level} rationale={risk.rationale}"
        + "\n\n" + format_blocking(blocking)
        + "\n\nNo comparable past case was found. Recommend REVIEW with a risk-justified confidence."
    )
    return system, user


def final_disposition_h(parsed, match, risk, retrieved, judged, instruction=None):
    system = _sys(instruction, DEFAULT_FINAL, CONTRACT_DISPOSITION)
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH: level={match.level} is_match={match.is_match} rationale={match.rationale}"
        + f"\n\nRISK (given): category={risk.category} level={risk.level} rationale={risk.rationale}"
        + f"\n\nSIMILARITY JUDGMENT: {judged.rationale}"
        + "\n\nRETRIEVED PAST CASES (judged comparable: "
        + f"{', '.join(judged.similar_case_ids) or 'none'}):\n" + _retrieved_block(retrieved)
    )
    return system, user
