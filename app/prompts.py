from models.adjudication import ParsedCase, MatchQuality, RiskClassification, SimilarityJudgment
from models.schemas import RetrievedCase

MAX_NOTES = 2000

RISK_CATEGORY_GUIDE = (
    "Risk categories (choose exactly one):\n"
    "- Sanctions/BIS/Terrorism: OFAC/UN/EU sanctions, SDN/SDGT designations, "
    "terrorism financing, or BIS/export-control denied parties. Highest severity when confirmed.\n"
    "- PEP: a politically exposed person — senior government/state official, "
    "state-owned-enterprise executive, or their close associate/family.\n"
    "- Unauthorized Bank: unlicensed or unauthorized financial institution / shell bank.\n"
    "- Regulatory/SOE/FATF: regulatory enforcement action, state-owned enterprise "
    "status, or FATF high-risk-jurisdiction concern (that is NOT adverse media).\n"
    "- Adverse Media: negative news not covered above — fraud, tax evasion, drug or "
    "human trafficking, corruption, money-laundering allegations, criminal charges/convictions.\n"
    "- Other: none of the above, or insufficient information to classify.\n"
    "Severity: confirmed sanctions/terrorism/SDN -> High; PEP or serious criminal "
    "adverse media -> Medium/High; minor or dated adverse media -> Low/Medium."
)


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


def non_match_confidence_prompt(parsed: ParsedCase, match: MatchQuality,
                                trace_block: str = "") -> tuple[str, str]:
    """Ask how sure the model is that this is NOT the same entity.

    Note the meaning of `confidence` here is deliberately narrow and stated
    explicitly: certainty in the non-match finding. On the REVIEW paths the same
    field carries an urgency reading, which is a long-standing inconsistency;
    this path at least defines its own term.
    """
    system = (
        "You have already determined that the SCREENED PARTY and the MATCHED LISTED "
        "ENTITY are NOT the same real-world entity, so this alert will be cleared. "
        "State how confident you are in that NON-MATCH finding.\n\n"
        "confidence 1.0 = certain they are different entities (e.g. a decisive "
        "conflict such as a different city, country or date of birth).\n"
        "confidence 0.5 = the evidence is thin — the names simply differ somewhat and "
        "little else could be compared.\n"
        "Be honest when the determination rests on very little: a clear based only on "
        "a partial name difference, with no address, DOB or identifier available to "
        "check, deserves a LOW confidence. Do not inflate it.\n\n"
        "Reason ONLY from the fields provided. Respond with ONLY a JSON object: "
        '{"confidence": 0.0-1.0, "rationale": "..."}.'
    )
    user = (
        "CLEARED ALERT:\n" + _case_block(parsed)
        + f"\n\nNON-MATCH FINDING: level={match.level} "
        f"agreeing_fields={match.agreeing_fields} differing_fields={match.differing_fields}\n"
        f"rationale={match.rationale}"
    )
    # /adjudicate/fast supplies the computed trace so the judgement rests on which
    # fields actually conflicted and how much was checkable, rather than on the
    # model re-reading its own rationale string.
    if trace_block:
        user += ("\n\n" + trace_block
                 + "\n\nA MISMATCH row is positive proof of a different entity and "
                   "supports HIGH confidence. Low evidence_coverage means little could "
                   "be checked and supports LOW confidence.")
    user += "\n\nHow confident are you that these are genuinely different entities?"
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


def risk_classification_prompt(parsed: ParsedCase) -> tuple[str, str]:
    system = (
        "You classify the RISK of a watchlist LISTING. This is independent of "
        "whether the alert is a true match and independent of any past cases — "
        "judge the listing on its own content. " + RISK_CATEGORY_GUIDE + " Reason "
        "ONLY from the listing text provided; do not use outside knowledge. Respond "
        'with ONLY a JSON object: {"category": one of the categories above, '
        '"level": "High"|"Medium"|"Low", "rationale": "..."}.'
    )
    # Risk classification must see the FULL verbatim listing so it never misses a
    # risk-bearing field the structured parse doesn't extract (e.g. a "Reason:"
    # line). This is scoped to the risk step only — match-quality decides identity
    # from the structured fields, not the risk reason.
    raw = (parsed.listing.get("raw") or "")[:MAX_NOTES]
    user = (
        "Classify the risk of this listing:\n\n" + _case_block(parsed)
        + f"\n\nFull listing text (verbatim): {raw or 'n/a'}"
    )
    return system, user


def disposition_no_precedent_prompt(parsed: ParsedCase, match: MatchQuality, risk: RiskClassification) -> tuple[str, str]:
    system = (
        "You produce an ADVISORY disposition for a GENUINE watchlist match for which "
        "NO comparable historical precedent was found. Without a precedent you must "
        "NOT auto-FLAG and must NOT auto-CLEAR — recommend REVIEW so a human "
        "confirms. Set confidence to reflect how strongly this warrants prioritized "
        "human attention: a high-severity risk (e.g. Sanctions/BIS/Terrorism) genuine "
        "match should get HIGH confidence (it needs urgent review); a low-severity "
        "risk should get lower confidence. Reason only from the provided fields and "
        'the given risk. Respond with ONLY a JSON object: {"disposition": "REVIEW", '
        '"confidence": 0.0-1.0, "cited_case_ids": [], "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nRISK: category={risk.category} level={risk.level} rationale={risk.rationale}"
        + "\n\nNo comparable past case was found. Recommend REVIEW with a risk-justified confidence."
    )
    return system, user


def final_disposition_prompt(parsed: ParsedCase, match: MatchQuality, risk: RiskClassification,
                             retrieved: list[RetrievedCase],
                             judged: SimilarityJudgment) -> tuple[str, str]:
    system = (
        "You produce an ADVISORY disposition for a human compliance analyst. You are "
        "GIVEN a risk classification (category + severity) — use it; do NOT re-derive "
        "risk. Using the match assessment, the given risk, and the cited similar PAST "
        "decisions, recommend one of FLAG, REVIEW, or CLEAR. Cite the past case_ids "
        "you relied on, using ONLY ids from the provided list. If the evidence is weak "
        "or conflicting, prefer REVIEW. "
        "Precedent-consensus rule: if all or most of the cited precedents were "
        "historically dispositioned likely_not_match (analyst-cleared), weigh that "
        "strongly toward CLEAR or REVIEW rather than FLAG — UNLESS the given risk "
        "severity is High (e.g. a confirmed Sanctions/BIS/Terrorism match), in which "
        "case default to REVIEW (not FLAG) so a human still confirms. Do not FLAG "
        "solely on the listing's risk when the comparable history is consistently cleared. "
        "Reason only from the provided facts, the given "
        "risk, and the cited cases; never fabricate. Respond with ONLY a JSON object: "
        '{"disposition": "FLAG"|"REVIEW"|"CLEAR", "confidence": 0.0-1.0, '
        '"cited_case_ids": [ids], "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nRISK (given): category={risk.category} level={risk.level} "
        f"rationale={risk.rationale}"
        + f"\n\nSIMILARITY JUDGMENT: {judged.rationale}"
        + "\n\nRETRIEVED PAST CASES (the similarity judge marked these case_ids as "
        f"genuinely comparable: {', '.join(judged.similar_case_ids) or 'none'}):\n"
        + _retrieved_block(retrieved)
    )
    return system, user
