"""Merged prompts for the 2-call fast pipeline (/adjudicate/fast).

These combine two reasoning steps of the 4-call pipeline into a single LLM call
each, so the model reasons once instead of re-establishing context per step. The
instructions and JSON field contracts are copied verbatim from app/prompts.py so
the guidance the model receives is unchanged — only the packaging differs.
"""
from models.adjudication import (
    ComparisonTrace, ParsedCase, MatchQuality, RiskClassification,
)
from models.schemas import RetrievedCase

from app.comparison import format_comparison_trace
from app.prompts import (
    RISK_CATEGORY_GUIDE, MAX_NOTES, _case_block, _retrieved_block,
)


def match_and_risk_prompt(parsed: ParsedCase,
                          trace: ComparisonTrace | None = None,
                          retrieved: list[RetrievedCase] | None = None) -> tuple[str, str]:
    """Call A: match_quality + risk_classification in one pass.

    Both assessments only need the case/listing, and risk is explicitly independent
    of the match decision — so a single reasoning pass can produce both.
    """
    system = (
        "You are a watchlist/sanctions alert adjudication assistant. Perform TWO "
        "INDEPENDENT assessments of this alert in a single pass:\n\n"
        "(1) MATCH — Decide whether the incoming SCREENED PARTY and the MATCHED "
        "LISTED ENTITY are genuinely the same real-world entity. Weigh name "
        "similarity, entity type (person vs company), and country/city/address "
        "consistency. The vendor match score is a WEAK signal only — many true "
        "non-matches also score 98-100, so do not rely on it. Set is_match=false "
        "when the entities are clearly not the same (e.g. a company screened against "
        "an individual, or a different location/name).\n\n"
        "(2) RISK — Classify the RISK of the LISTING itself. This is INDEPENDENT of "
        "whether the alert is a true match; judge the listing on its own content. "
        + RISK_CATEGORY_GUIDE + "\n\n"
        "Reason ONLY from the fields provided; do not use outside knowledge.\n\n"
        "A deterministic comparison trace is supplied below. It was computed in code, "
        "not inferred. agreeing_fields and differing_fields MUST be drawn only from "
        "trace rows whose result is exact, partial or mismatch — never from a row "
        "marked unknown. A row marked unknown means the data was absent and the "
        "comparison could not be made; claiming agreement or disagreement on such a "
        "field is a factual error.\n\n"
        'Respond with ONLY a JSON object of this exact shape: {"match": {"level": '
        '"High"|"Medium"|"Low", "is_match": true|false, "agreeing_fields": [..], '
        '"differing_fields": [..], "rationale": "..."}, "risk": {"category": one of '
        'the risk categories above, "level": "High"|"Medium"|"Low", "rationale": '
        '"..."}}.'
    )
    # The risk assessment must see the FULL verbatim listing so it never misses a
    # risk-bearing field the structured parse doesn't extract (e.g. a "Reason:" line).
    raw = (parsed.listing.get("raw") or "")[:MAX_NOTES]
    user = (
        "Assess this alert (match + risk):\n\n" + _case_block(parsed)
        + f"\n\nFull listing text (verbatim, for the risk assessment): {raw or 'n/a'}"
    )
    if trace is not None:
        user += "\n\n" + format_comparison_trace(trace)
    if retrieved:
        # History is shown BEFORE the match decision, not after it. If a past case
        # covers this same entity, its analyst verdict is direct evidence for or
        # against is_match -- previously the model never saw it in time to matter.
        user += ("\n\nPREVIOUSLY ADJUDICATED CASES (retrieved from the corpus). If one "
                 "concerns the SAME entity, its analyst verdict is strong evidence: a "
                 "past verdict of likely_match or pep weighs against declaring this a "
                 "non-match.\n" + _retrieved_block(retrieved))
    return system, user


def similarity_and_disposition_prompt(parsed: ParsedCase, match: MatchQuality,
                                      risk: RiskClassification,
                                      retrieved: list[RetrievedCase]) -> tuple[str, str]:
    """Call B: similarity judgment + final disposition in one pass (High/Medium match)."""
    system = (
        "You adjudicate a GENUINE watchlist match against retrieved PAST adjudicated "
        "cases. Perform TWO steps in a single pass:\n\n"
        "(1) SIMILARITY — Decide which past cases are genuinely comparable (same or "
        "clearly analogous entity, pattern, and context — not merely superficially "
        "similar). Use ONLY the case_ids from the provided list; never invent an id. "
        "If none are genuinely comparable, return an empty list and "
        "are_any_similar=false.\n\n"
        "(2) DISPOSITION — Using the match assessment, the GIVEN risk (do NOT "
        "re-derive risk), and the cited comparable PAST decisions, recommend one of "
        "FLAG, REVIEW, or CLEAR. Cite the past case_ids you relied on, using ONLY ids "
        "from the provided list. If the evidence is weak or conflicting, prefer "
        "REVIEW. Precedent-consensus rule: if all or most of the cited precedents "
        "were historically dispositioned likely_not_match (analyst-cleared), weigh "
        "that strongly toward CLEAR or REVIEW rather than FLAG — UNLESS the given risk "
        "severity is High (e.g. a confirmed Sanctions/BIS/Terrorism match), in which "
        "case default to REVIEW (not FLAG) so a human still confirms. Do not FLAG "
        "solely on the listing's risk when the comparable history is consistently "
        "cleared.\n\n"
        "Reason ONLY from the provided current alert, the given risk, and the "
        "retrieved cases; never fabricate. Respond with ONLY a JSON object of this "
        'exact shape: {"similarity": {"similar_case_ids": [ids from the list], '
        '"are_any_similar": true|false, "rationale": "..."}, "disposition": '
        '{"disposition": "FLAG"|"REVIEW"|"CLEAR", "confidence": 0.0-1.0, '
        '"cited_case_ids": [ids], "rationale": "..."}}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nRISK (given): category={risk.category} level={risk.level} "
        f"rationale={risk.rationale}"
        + "\n\nRETRIEVED PAST CASES:\n" + _retrieved_block(retrieved)
    )
    return system, user
