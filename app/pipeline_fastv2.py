"""/adjudicate/fastv2: deterministic gate in front of the merged 2-call pipeline.

Differences from /adjudicate/fast (app/pipeline_merged.py, unchanged):

1. SCORE GATE. When the deterministic score is below MATCH_THRESHOLD (0.80) the LLM
   is NOT called. The case is answered from the comparison trace alone:
     - same entity previously CONFIRMED by an analyst -> REVIEW, confidence 0.00
       (no model assessment; a human decides), gate "prior_confirmed_hit"
     - otherwise -> CLEAR, confidence 0.50 + 0.49 x (0.80 - score) / 0.80, capped
       at 0.99, gate "score_below_threshold"
   Both carry a written reason listing every field's points and the total.
   By decision this includes exact names: an identical name in a different country
   (1.00 - 0.25 = 0.75) clears without a risk assessment.

2. HISTORY FROM SQLITE. The same-entity check reads EVERY past case from
   rag.history (OFAC name score >= 0.95), not only the top-k Chroma neighbours.
   Used on both paths.

3. EMBEDDING CACHE. On the >= 0.80 path the Chroma precedents are retrieved with a
   cached query embedding.

At or above 0.80 the decision logic is the merged pipeline's, step for step.
"""
from app.comparison import (
    MATCH_THRESHOLD, NAME_EVAL_FLOOR, _POSITIVE_VERDICTS, build_comparison_trace,
    format_comparison_trace, format_prior_history,
)
from app.pipeline import _precedents, parse_case
from app.pipeline_merged import _screened_name
from app.prompts import disposition_no_precedent_prompt, non_match_confidence_prompt
from app.prompts_merged import match_and_risk_prompt, similarity_and_disposition_prompt
from models.adjudication import (
    FastV2AdjudicationResult, FinalDisposition, MatchAndRisk, MatchQuality,
    NonMatchConfidence, SimilarityAndDisposition,
)

GATE_BELOW_THRESHOLD = "score_below_threshold"
GATE_PRIOR_CONFIRMED = "prior_confirmed_hit"

_LABELS = {
    "name": "Name", "alias": "Alias", "entity_type": "Entity type",
    "address.country": "Country", "country_risk": "High-risk country",
    "address.state": "State", "address.city": "City", "dob": "DOB", "id": "ID",
}


def auto_clear_confidence(score: float) -> float:
    """How sure the deterministic clear is: 0.51 just under the threshold, rising
    to 0.99 for a pair with nothing in common."""
    return round(min(0.99, 0.50 + 0.49 * (MATCH_THRESHOLD - score) / MATCH_THRESHOLD), 2)


def _field_lists(comparison) -> tuple[list[str], list[str]]:
    agreeing = [r.field for r in comparison.comparisons
                if r.result in ("exact", "partial") and r.field != "country_risk"]
    differing = [r.field for r in comparison.comparisons
                 if r.result == "mismatch" and r.field != "country_risk"]
    return agreeing, differing


def explain_score(comparison) -> str:
    """Every scored field with its points, then the total against the threshold."""
    parts, drag = [], []
    for r in comparison.comparisons:
        label = _LABELS.get(r.field)
        if not label:
            continue                      # street / other: reported, never scored
        if r.method == "not_evaluated":
            parts.append(f"{label}: not evaluated (name below the {NAME_EVAL_FLOOR:.2f} floor)")
            continue
        pts = (f"{r.score_contribution:.4f}" if r.field in ("name", "alias")
               else f"{r.score_contribution:+.2f}")
        if r.field == "country_risk":
            on_list = "on the high-risk list" if r.result == "exact" else "not on the high-risk list"
            parts.append(f"{label}: {pts} ({r.input_value} {on_list})")
            continue
        parts.append(f"{label}: {pts} {r.result} "
                     f"(screened: {r.input_value}; listing: {r.candidate_value})")
        if r.field not in ("name", "alias") and r.score_contribution < 0:
            drag.append(f"{label.lower()} {r.result} {r.score_contribution:+.2f}")
    name = next((r for r in comparison.comparisons if r.field in ("name", "alias")
                 and r.score_contribution > 0), None)
    if name is None or name.score_contribution < NAME_EVAL_FLOOR:
        why = "the name is too dissimilar for any other field to be compared"
    elif drag:
        why = "the name is offset by " + ", ".join(drag)
    else:
        why = "the name similarity alone does not reach the threshold"
    return (f"Score {comparison.deterministic_score:.4f} is below the {MATCH_THRESHOLD:.2f} "
            f"match threshold: {why}. " + "; ".join(parts) + ".")


def _history_sentence(prior, confirmed) -> str:
    if confirmed:
        ids = ", ".join(f"case {r.id} ({r.metadata.get('verdict')})" for r in confirmed)
        return (f"This entity was previously confirmed by an analyst ({ids}), so it is "
                "routed to human review rather than cleared.")
    if prior:
        ids = ", ".join(f"case {r.id} ({r.metadata.get('verdict')})" for r in prior)
        return f"Prior adjudications of this entity, none confirmed: {ids}."
    return "No prior adjudication of this entity in the history."


def adjudicate_fastv2(case, *, llm, store, history, settings) -> FastV2AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    score = comparison.deterministic_score
    trace.append(f"comparison: deterministic_score={score:.2f} "
                 f"coverage={comparison.evidence_coverage:.2f}")
    blocked = [c.check for c in comparison.blocking_checks if c.result == "fail"]
    if blocked:
        trace.append("comparison: hard-fact conflicts on " + ", ".join(blocked))

    # Same-entity history from SQLite: every past case, not only the top-k.
    prior = history.same_entity(_screened_name(comparison))
    confirmed = [r for r in prior if (r.metadata or {}).get("verdict", "") in _POSITIVE_VERDICTS]
    if prior:
        trace.append("prior history (sqlite): " +
                     ", ".join(f"{r.id}={r.metadata.get('verdict')}" for r in prior))

    # ---- deterministic gate: below the threshold the LLM is never called ----------
    if score < MATCH_THRESHOLD:
        agreeing, differing = _field_lists(comparison)
        reason = explain_score(comparison)
        history_note = _history_sentence(prior, confirmed)
        mq = MatchQuality(level="Low", is_match=False, agreeing_fields=agreeing,
                          differing_fields=differing, rationale=reason)
        if confirmed:
            trace.append(f"gate: score {score:.2f} < {MATCH_THRESHOLD:.2f} but a prior "
                         "confirmed hit exists -> REVIEW (deterministic, LLM not called)")
            return FastV2AdjudicationResult(
                id=case.id, disposition="REVIEW", confidence=0.0, match_quality=mq,
                risk=None, precedents=_precedents(prior),
                cited_case_ids=[r.id for r in confirmed],
                rationale=("REVIEW (not sent to the LLM; confidence 0.00 = no model "
                           f"assessment, a human must decide). {history_note} {reason}"),
                trace=trace, comparison_trace=comparison,
                llm_called=False, gate=GATE_PRIOR_CONFIRMED)
        confidence = auto_clear_confidence(score)
        trace.append(f"gate: score {score:.2f} < {MATCH_THRESHOLD:.2f} -> CLEAR "
                     f"(deterministic, LLM not called) confidence={confidence}")
        return FastV2AdjudicationResult(
            id=case.id, disposition="CLEAR", confidence=confidence, match_quality=mq,
            risk=None, precedents=_precedents(prior), cited_case_ids=[],
            rationale=f"CLEAR (not sent to the LLM). {reason} {history_note}",
            trace=trace, comparison_trace=comparison,
            llm_called=False, gate=GATE_BELOW_THRESHOLD)

    # ---- at or above the threshold: the merged pipeline's LLM path ----------------
    trace.append(f"gate: score {score:.2f} >= {MATCH_THRESHOLD:.2f} -> LLM")
    retrieved = store.query_embedding(history.cached_embedding(parsed.query_text, store.embedder),
                                      settings.top_k)
    retrieved_ids = {r.id for r in retrieved}
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")
    prior_note = format_prior_history(prior)

    def _rationale(text: str) -> str:
        return f"{text} {prior_note}".strip() if prior_note else text

    mar: MatchAndRisk = llm.chat_json(*match_and_risk_prompt(parsed, comparison, prior), MatchAndRisk)
    mq, risk = mar.match, mar.risk
    mq.agreeing_fields, mq.differing_fields = _field_lists(comparison)
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    def _result(**kw):
        return FastV2AdjudicationResult(id=case.id, match_quality=mq, trace=trace,
                                        comparison_trace=comparison, llm_called=True,
                                        gate=None, **kw)

    if not mq.is_match:
        if confirmed:
            ids = [r.id for r in confirmed]
            trace.append("gate: contradicts prior adjudication (" +
                         ", ".join(f"{r.id}={r.metadata.get('verdict')}" for r in confirmed) +
                         ") -> REVIEW")
            fd: FinalDisposition = llm.chat_json(
                *disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
            return _result(
                disposition="REVIEW", confidence=fd.confidence, risk=risk,
                precedents=precedents, cited_case_ids=ids,
                rationale=_rationale("The model judged this a non-match, but the same entity was "
                                     "previously adjudicated as a genuine match — routed to human "
                                     "review rather than cleared. " + fd.rationale))
        name_row = next((r for r in comparison.comparisons if r.field == "name"), None)
        if risk is not None and risk.level == "High" and name_row and name_row.result == "exact":
            trace.append(f"gate: high risk ({risk.category}) with an exact name match "
                         "-> REVIEW (auto-clear blocked)")
            fd = llm.chat_json(*disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
            return _result(
                disposition="REVIEW", confidence=fd.confidence, risk=risk,
                precedents=precedents, cited_case_ids=[],
                rationale=_rationale(
                    "The model judged this a non-match, but the listed entity carries "
                    f"HIGH {risk.category} risk and the name matched exactly — routed to "
                    "human review rather than cleared. " + fd.rationale))
        nm: NonMatchConfidence = llm.chat_json(
            *non_match_confidence_prompt(parsed, mq, format_comparison_trace(comparison)),
            NonMatchConfidence)
        trace.append(f"gate: not a genuine match -> CLEAR (no risk used) confidence={nm.confidence}")
        return _result(
            disposition="CLEAR", confidence=nm.confidence, risk=None, precedents=precedents,
            rationale=_rationale("No genuine match to the listed entity — cleared. "
                                 + mq.rationale + " " + nm.rationale))

    trace.append(f"risk: category={risk.category} level={risk.level}")
    if mq.level == "Low":
        fd = llm.chat_json(*disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
        trace.append(f"gate: weak (Low) match -> REVIEW (risk-informed) confidence={fd.confidence}")
        return _result(disposition="REVIEW", confidence=fd.confidence, risk=risk,
                       similarity=None, precedents=precedents, cited_case_ids=[],
                       rationale=_rationale(fd.rationale))

    sd: SimilarityAndDisposition = llm.chat_json(
        *similarity_and_disposition_prompt(parsed, mq, risk, retrieved), SimilarityAndDisposition)
    sj, fd = sd.similarity, sd.disposition
    sj.similar_case_ids = [c for c in sj.similar_case_ids if c in retrieved_ids]
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")
    if not sj.are_any_similar:
        trace.append(f"gate: no comparable precedent -> REVIEW (risk-informed) confidence={fd.confidence}")
        return _result(disposition="REVIEW", confidence=fd.confidence, risk=risk, similarity=sj,
                       precedents=precedents, cited_case_ids=[], rationale=_rationale(fd.rationale))
    cited = [c for c in fd.cited_case_ids if c in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return _result(disposition=fd.disposition, confidence=fd.confidence, risk=risk, similarity=sj,
                   precedents=precedents, cited_case_ids=cited, rationale=_rationale(fd.rationale))
