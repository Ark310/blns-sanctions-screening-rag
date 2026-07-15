from models.adjudication import ParsedCase, MatchQuality, SimilarityJudgment
from models.schemas import RetrievedCase

MAX_NOTES = 2000


def _listing_block(listing: dict) -> str:
    notes = (listing.get("notes") or "")[:MAX_NOTES]
    lines = [
        f"Listed name: {listing.get('listed_name') or 'n/a'}",
        f"Listing countries: {', '.join(listing.get('countries') or []) or 'n/a'}",
        f"AKAs: {', '.join(listing.get('akas') or []) or 'n/a'}",
        f"Position: {listing.get('position') or 'n/a'}",
        f"Notes: {notes or 'n/a'}",
    ]
    return "\n".join(lines)


def _case_block(parsed: ParsedCase) -> str:
    return (
        f"Screened party fields: {parsed.search.get('raw') or 'n/a'}\n"
        f"Matched listed entity name(s): {', '.join(parsed.matched_names) or 'n/a'}\n"
        f"Vendor match score: {parsed.xml_score if parsed.xml_score is not None else 'n/a'}\n"
        f"{_listing_block(parsed.listing)}"
    )


def match_quality_prompt(parsed: ParsedCase) -> tuple[str, str]:
    system = (
        "You are a watchlist/sanctions alert adjudication assistant. Decide whether "
        "the incoming SCREENED PARTY and the MATCHED LISTED ENTITY are genuinely the "
        "same real-world entity. Weigh name similarity, entity type (person vs "
        "company), and country/city/address consistency. The vendor match score is a "
        "WEAK signal only — many true non-matches also score 98-100, so do not rely "
        "on it. Reason ONLY from the fields provided; do not use outside knowledge. "
        'Respond with ONLY a JSON object: {"level": "High"|"Medium"|"Low", '
        '"is_match": true|false, "agreeing_fields": [..], "differing_fields": [..], '
        '"rationale": "..."}. Set is_match=false when the entities are clearly not '
        "the same (e.g. a company screened against an individual, or a different "
        "location/name)."
    )
    user = "Assess this alert:\n\n" + _case_block(parsed)
    return system, user


def _retrieved_block(retrieved: list[RetrievedCase]) -> str:
    blocks = []
    for r in retrieved:
        verdict = r.metadata.get("verdict", "unknown")
        remarks = (r.metadata.get("remarks") or "")[:400]
        blocks.append(
            f"[case_id={r.id}] verdict={verdict} distance={r.distance:.3f}\n"
            f"  case: {r.document[:400]}\n"
            f"  analyst_remarks: {remarks}"
        )
    return "\n\n".join(blocks) if blocks else "(no past cases retrieved)"


def similarity_judge_prompt(parsed: ParsedCase, retrieved: list[RetrievedCase]) -> tuple[str, str]:
    system = (
        "You compare a CURRENT watchlist alert against retrieved PAST adjudicated "
        "cases. Decide which past cases are genuinely comparable — same or clearly "
        "analogous entity, pattern, and context — not merely superficially similar. "
        "Reason ONLY from the provided current alert and retrieved cases; do not "
        "use outside knowledge. Use ONLY the case_ids from the provided list; never "
        "invent an id. If none are genuinely comparable, return an empty list and "
        "are_any_similar=false. "
        'Respond with ONLY a JSON object: {"similar_case_ids": [ids from the list], '
        '"are_any_similar": true|false, "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + "\n\nRETRIEVED PAST CASES:\n" + _retrieved_block(retrieved)
    )
    return system, user


def final_disposition_prompt(parsed: ParsedCase, match: MatchQuality,
                             retrieved: list[RetrievedCase],
                             judged: SimilarityJudgment) -> tuple[str, str]:
    system = (
        "You produce an ADVISORY disposition for a human compliance analyst. Using "
        "the match assessment, the listing (for risk), and the cited similar PAST "
        "decisions, recommend one of FLAG, REVIEW, or CLEAR. Guidance: a genuine "
        "match to a high-risk listing (sanctions/BIS/terrorism, PEP, unauthorized "
        "bank, regulatory/SOE/FATF) → FLAG; medium or uncertain → REVIEW; low risk "
        "or a strong CLEAR precedent → CLEAR. Cite the past case_ids you relied on, "
        "using ONLY ids from the provided list. If the evidence is weak or "
        "conflicting, prefer REVIEW rather than a confident FLAG/CLEAR. Reason only "
        "from the provided facts and cited cases; never fabricate. Respond with ONLY "
        'a JSON object: {"disposition": "FLAG"|"REVIEW"|"CLEAR", "confidence": '
        '0.0-1.0, "risk_category": "...", "risk_level": "High"|"Medium"|"Low", '
        '"cited_case_ids": [ids], "rationale": "..."}.'
    )
    judged_ids = ", ".join(judged.similar_case_ids) if judged.similar_case_ids else "none"
    header = (
        "RETRIEVED PAST CASES (the similarity judge marked these case_ids as "
        f"genuinely comparable: {judged_ids}):"
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nSIMILARITY JUDGMENT: {judged.rationale}"
        + f"\n\n{header}\n" + _retrieved_block(retrieved)
    )
    return system, user
