"""Merged 2-call adjudication pipeline (serves /adjudicate/fast).

Same decision structure and safety gates as the 4-call app/pipeline.adjudicate,
but collapses match+risk into one LLM call and similarity+disposition into another,
so a genuine match costs 2 reasoning passes instead of 4.

RETRIEVAL ORDER
---------------
Unlike the 4-call pipeline, retrieval runs BEFORE the match decision. In the
original ordering `store.query` sat behind the `is_match` gate, so a case the
model judged a non-match never consulted history at all -- an entity a human had
previously confirmed as a real hit could be silently re-cleared, with an empty
`precedents` list hiding the fact that nothing was ever looked up. The query text
is built by `parse_case` and does not depend on the match decision, so there is
no reason to defer it. Cost is one extra embedding call on the non-match path.
"""
from app.comparison import (
    build_comparison_trace, contradicting_precedents, format_comparison_trace,
    format_prior_history, same_entity_precedents,
)
from app.pipeline import parse_case, _precedents
from app.prompts import disposition_no_precedent_prompt, non_match_confidence_prompt
from app.prompts_merged import (
    match_and_risk_prompt, similarity_and_disposition_prompt,
)
from models.adjudication import (
    FastAdjudicationResult, FinalDisposition, MatchAndRisk, NonMatchConfidence,
    SimilarityAndDisposition,
)


def _screened_name(comparison) -> str:
    """The screened party's name as the deterministic trace resolved it."""
    row = next((r for r in comparison.comparisons if r.field == "name"), None)
    return row.input_value if row and row.input_value != "unknown" else ""


def adjudicate_merged(case, *, llm, store, settings) -> FastAdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)

    # Deterministic field-level evidence, computed before any LLM call so the model
    # reasons over verified facts instead of inferring which fields agree.
    comparison = build_comparison_trace(case, parsed)
    trace.append(f"comparison: deterministic_score={comparison.deterministic_score:.2f} "
                 f"coverage={comparison.evidence_coverage:.2f}")
    blocked = [c.check for c in comparison.blocking_checks if c.result == "fail"]
    if blocked:
        trace.append("comparison: hard-fact conflicts on " + ", ".join(blocked))

    # Retrieve FIRST so the match decision is made with prior adjudications in view.
    retrieved = store.query(parsed.query_text, settings.top_k)
    retrieved_ids = {r.id for r in retrieved}
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")

    # An entity already in the corpus must never be presented as novel, whichever
    # way it was previously dispositioned -- a prior false positive is as much a
    # part of the audit trail as a prior confirmed hit.
    prior = same_entity_precedents(_screened_name(comparison), retrieved)
    prior_note = format_prior_history(prior)
    if prior:
        trace.append("prior history: same entity previously adjudicated (" +
                     ", ".join(f"{r.id}={r.metadata.get('verdict')}" for r in prior) + ")")

    def _rationale(text: str) -> str:
        return f"{text} {prior_note}".strip() if prior_note else text

    # --- Call A: match_quality + risk_classification in one pass ---
    # Only SAME-ENTITY precedents go into the match prompt. Injecting all five
    # retrieved cases biased the decision toward non-match: the corpus is
    # overwhelmingly likely_not_match, so unrelated "not a match" examples talked
    # the model out of genuine hits. Irrelevant precedents are noise here; they
    # still reach the similarity call below, where judging relevance is the job.
    mar: MatchAndRisk = llm.chat_json(
        *match_and_risk_prompt(parsed, comparison, prior), MatchAndRisk
    )
    mq = mar.match
    risk = mar.risk

    # Overwrite the model's field lists with the deterministic ones. Prompt
    # instructions alone are not enough: qwen3:8b reports every UNKNOWN row under
    # differing_fields, which turns "not verifiable" into "verified conflict".
    # level/is_match/rationale remain the model's judgement -- only the factual
    # field lists are replaced. country_risk is left out of both: it says whether
    # our country is high-risk, not whether the two parties agree.
    mq.agreeing_fields = [r.field for r in comparison.comparisons
                          if r.result in ("exact", "partial") and r.field != "country_risk"]
    mq.differing_fields = [r.field for r in comparison.comparisons
                           if r.result == "mismatch" and r.field != "country_risk"]
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    if not mq.is_match:
        # Safety net: never auto-clear an entity a human previously confirmed.
        contradicting = contradicting_precedents(_screened_name(comparison), retrieved)
        if contradicting:
            ids = [r.id for r in contradicting]
            trace.append("gate: contradicts prior adjudication (" +
                         ", ".join(f"{r.id}={r.metadata.get('verdict')}" for r in contradicting) +
                         ") -> REVIEW")
            fd: FinalDisposition = llm.chat_json(
                *disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition
            )
            return FastAdjudicationResult(
                id=case.id, disposition="REVIEW", confidence=fd.confidence,
                match_quality=mq, risk=risk, precedents=precedents,
                cited_case_ids=ids,
                rationale=_rationale("The model judged this a non-match, but the same entity was "
                                     "previously adjudicated as a genuine match — routed to human "
                                     "review rather than cleared. " + fd.rationale),
                trace=trace, comparison_trace=comparison,
            )

        # Second safety net: never auto-clear a HIGH-risk listing whose name matched
        # exactly. The merged call already produced a risk assessment even on the
        # non-match path -- discarding it meant a sanctions hit could be cleared on
        # the model's is_match call alone. Observed live: an exact-name match against
        # a sanctions listing was CLEARed because the model read the listing's
        # "Nationality: Pakistan" as contradicting a UAE residence, which confuses
        # nationality with residence and is not evidence of a different person.
        name_row = next((r for r in comparison.comparisons if r.field == "name"), None)
        if risk is not None and risk.level == "High" and name_row and name_row.result == "exact":
            trace.append(f"gate: high risk ({risk.category}) with an exact name match "
                         "-> REVIEW (auto-clear blocked)")
            fd = llm.chat_json(*disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
            return FastAdjudicationResult(
                id=case.id, disposition="REVIEW", confidence=fd.confidence,
                match_quality=mq, risk=risk, precedents=precedents, cited_case_ids=[],
                rationale=_rationale(
                    "The model judged this a non-match, but the listed entity carries "
                    f"HIGH {risk.category} risk and the name matched exactly — routed to "
                    "human review rather than cleared. " + fd.rationale),
                trace=trace, comparison_trace=comparison,
            )

        # Ask the model how sure it is, grounded in the deterministic trace, rather
        # than reporting a constant that read the same for a decisive conflict and
        # for a clear resting on almost nothing.
        nm: NonMatchConfidence = llm.chat_json(
            *non_match_confidence_prompt(parsed, mq, format_comparison_trace(comparison)),
            NonMatchConfidence,
        )
        trace.append(f"gate: not a genuine match -> CLEAR (no risk used) confidence={nm.confidence}")
        return FastAdjudicationResult(
            id=case.id, disposition="CLEAR", confidence=nm.confidence,
            match_quality=mq, risk=None, precedents=precedents,
            rationale=_rationale("No genuine match to the listed entity — cleared. "
                                 + mq.rationale + " " + nm.rationale),
            trace=trace, comparison_trace=comparison,
        )

    trace.append(f"risk: category={risk.category} level={risk.level}")

    # Weak (Low) genuine match -> risk-informed REVIEW (single disposition call).
    if mq.level == "Low":
        fd = llm.chat_json(*disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
        trace.append(f"gate: weak (Low) match -> REVIEW (risk-informed) confidence={fd.confidence}")
        return FastAdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=fd.confidence,
            match_quality=mq, risk=risk, similarity=None, precedents=precedents,
            cited_case_ids=[], rationale=_rationale(fd.rationale), trace=trace,
            comparison_trace=comparison,
        )

    # --- High/Medium: Call B (similarity + disposition in one pass) ---
    sd: SimilarityAndDisposition = llm.chat_json(
        *similarity_and_disposition_prompt(parsed, mq, risk, retrieved),
        SimilarityAndDisposition,
    )
    sj = sd.similarity
    fd = sd.disposition
    sj.similar_case_ids = [c for c in sj.similar_case_ids if c in retrieved_ids]
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")

    # Safety cap (identical to the 4-call pipeline): no comparable precedent -> REVIEW,
    # regardless of what the disposition field says.
    if not sj.are_any_similar:
        trace.append(f"gate: no comparable precedent -> REVIEW (risk-informed) confidence={fd.confidence}")
        return FastAdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=fd.confidence,
            match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
            cited_case_ids=[], rationale=_rationale(fd.rationale), trace=trace,
            comparison_trace=comparison,
        )

    cited = [c for c in fd.cited_case_ids if c in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return FastAdjudicationResult(
        id=case.id, disposition=fd.disposition, confidence=fd.confidence,
        match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
        cited_case_ids=cited, rationale=_rationale(fd.rationale), trace=trace,
        comparison_trace=comparison,
    )
