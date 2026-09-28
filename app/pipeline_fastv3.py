"""/adjudicate/fastv3: Python decides the facts and the risk, one short LLM call
judges identity and precedent, Python applies the policy.

  1. Parse
  2. Exact repeat       whole payload identical to a past alert (spacing/case ignored)
                        - every earlier decision whitelisted -> CLEAR (0.99)
                        - earlier decision(s) confirmed      -> REVIEW (0.00)
                        - earlier decisions disagree          -> REVIEW (0.00)
                        - otherwise (e.g. 'unclear')          -> continue
  3. Field score        < 0.80 -> CLEAR, or REVIEW when this same person was
                        previously confirmed (as in fastv2)
  4. Risk rating        source types from the listing wording and confirmed history
                        tags, rated from config/risk_sources.json (highest wins)
  5. Same-person history  SQLite, every past case (OFAC name >= 0.95)
  6. Cleared precedents the 3 most similar previously-CLEARED cases (cached embedding)
  7. ONE LLM call, thinking off: same_entity? same situation as a cleared case?
  8. Policy, in Python:
       not the same entity -> CLEAR (REVIEW if this person was confirmed before)
       same entity, High   -> FLAG
       same entity, Medium -> REVIEW
       same entity, Low    -> CLEAR only when the model named a cleared case it was
                              shown (and no confirmed history); otherwise REVIEW
/adjudicate/fast and /adjudicate/fastv2 are unchanged.
"""
from app.comparison import MATCH_THRESHOLD, _POSITIVE_VERDICTS, build_comparison_trace
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists, _history_sentence, auto_clear_confidence, explain_score
from app.pipeline_merged import _screened_name
from app.prompts_v3 import v3_prompt
from app.risk_sources import assess_risk
from models.adjudication import (
    FastV3AdjudicationResult, MatchQuality, RiskClassification, V3Judgement,
)
from rag.history import fingerprint_of_case

CLEARED_VERDICT = "likely_not_match"
REPEAT_CLEAR_CONFIDENCE = 0.99
CLEARED_K = 3

GATE_REPEAT_CLEARED = "exact_repeat_cleared"
GATE_REPEAT_CONFIRMED = "exact_repeat_confirmed"
GATE_REPEAT_MIXED = "exact_repeat_mixed"
GATE_BELOW_THRESHOLD = "score_below_threshold"
GATE_PRIOR_CONFIRMED = "prior_confirmed_hit"
GATE_AI_POLICY = "ai_policy"

POLICY_OUTCOME = {
    "High": "FLAG",
    "Medium": "REVIEW",
    "Low": "CLEAR only if it is the same situation as one of the previously cleared cases below; otherwise REVIEW",
}


def _risk_fields(risk):
    return dict(risk_rating=risk.rating,
                risk_sources=[f"{s.source} [{s.rating}] ({s.evidence})" for s in risk.sources])


def _risk_classification(risk) -> RiskClassification:
    return RiskClassification(category=risk.category, level=risk.rating,
                              rationale="Policy table (config/risk_sources.json): " + risk.summary())


def adjudicate_fastv3(case, *, llm, store, history, settings) -> FastV3AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    score = comparison.deterministic_score
    trace.append(f"comparison: deterministic_score={score:.2f} coverage={comparison.evidence_coverage:.2f}")
    agreeing, differing = _field_lists(comparison)

    def result(**kw):
        return FastV3AdjudicationResult(id=case.id, trace=trace, comparison_trace=comparison, **kw)

    def deterministic_mq(reason):
        return MatchQuality(level="Low", is_match=False, agreeing_fields=agreeing,
                            differing_fields=differing, rationale=reason)

    # ---- 2. exact repeat of a past alert ---------------------------------------------
    repeats = history.repeats(fingerprint_of_case(case))
    if repeats:
        verdicts = {(r.metadata or {}).get("verdict", "") for r in repeats}
        ids = [r.id for r in repeats]
        confirmed_ids = [r.id for r in repeats if (r.metadata or {}).get("verdict") in _POSITIVE_VERDICTS]
        cleared_ids = [r.id for r in repeats if (r.metadata or {}).get("verdict") == CLEARED_VERDICT]
        risk = assess_risk(case.xml_listing, repeats)
        trace.append("exact repeat: " + ", ".join(f"{r.id}={r.metadata.get('verdict')}" for r in repeats))
        if confirmed_ids and cleared_ids:
            reason = (f"REVIEW (not sent to the LLM): this exact alert was decided differently before "
                      f"(confirmed: {', '.join(confirmed_ids)}; cleared: {', '.join(cleared_ids)}).")
            trace.append("gate: exact repeat with conflicting past verdicts -> REVIEW")
            return result(disposition="REVIEW", confidence=0.0, match_quality=deterministic_mq(reason),
                          risk=_risk_classification(risk), precedents=_precedents(repeats),
                          cited_case_ids=ids, rationale=reason, llm_called=False,
                          gate=GATE_REPEAT_MIXED, rule_applied="exact_repeat_conflicting_verdicts",
                          **_risk_fields(risk))
        if confirmed_ids:
            reason = (f"REVIEW (not sent to the LLM): this exact alert was previously CONFIRMED "
                      f"({', '.join(confirmed_ids)}); a confirmed alert is never auto-cleared.")
            trace.append("gate: exact repeat of a confirmed alert -> REVIEW")
            return result(disposition="REVIEW", confidence=0.0, match_quality=deterministic_mq(reason),
                          risk=_risk_classification(risk), precedents=_precedents(repeats),
                          cited_case_ids=confirmed_ids, rationale=reason, llm_called=False,
                          gate=GATE_REPEAT_CONFIRMED, rule_applied="exact_repeat_confirmed",
                          **_risk_fields(risk))
        if verdicts == {CLEARED_VERDICT}:
            first = repeats[0]
            reason = (f"CLEAR (not sent to the LLM): identical to previously cleared alert(s) "
                      f"{', '.join(cleared_ids)}. Analyst reason: "
                      f"{(first.metadata.get('remarks') or 'n/a')[:300]}")
            trace.append(f"gate: exact repeat, always cleared -> CLEAR confidence={REPEAT_CLEAR_CONFIDENCE}")
            return result(disposition="CLEAR", confidence=REPEAT_CLEAR_CONFIDENCE,
                          match_quality=deterministic_mq(reason), risk=None,
                          precedents=_precedents(repeats), cited_case_ids=cleared_ids,
                          rationale=reason, llm_called=False, gate=GATE_REPEAT_CLEARED,
                          rule_applied="exact_repeat_always_cleared", **_risk_fields(risk))
        trace.append("exact repeat: no reusable decision (e.g. 'unclear') -> continue")

    # ---- 3. field score, with the same-person history check --------------------------
    prior = history.same_entity(_screened_name(comparison))
    confirmed = [r for r in prior if (r.metadata or {}).get("verdict", "") in _POSITIVE_VERDICTS]
    if prior:
        trace.append("prior history (sqlite): " + ", ".join(f"{r.id}={r.metadata.get('verdict')}" for r in prior))
    risk = assess_risk(case.xml_listing, prior)
    trace.append(f"risk: {risk.rating} from {risk.summary()}")
    if score < MATCH_THRESHOLD:
        reason = explain_score(comparison)
        note = _history_sentence(prior, confirmed)
        if confirmed:
            trace.append(f"gate: score {score:.2f} < {MATCH_THRESHOLD:.2f} but a prior confirmed hit exists "
                         "-> REVIEW (LLM not called)")
            text = ("REVIEW (not sent to the LLM; confidence 0.00 = no model assessment, a human must "
                    f"decide). {note} {reason}")
            return result(disposition="REVIEW", confidence=0.0, match_quality=deterministic_mq(reason),
                          risk=_risk_classification(risk), precedents=_precedents(prior),
                          cited_case_ids=[r.id for r in confirmed], rationale=text, llm_called=False,
                          gate=GATE_PRIOR_CONFIRMED, rule_applied="score_below_threshold_prior_confirmed",
                          **_risk_fields(risk))
        conf = auto_clear_confidence(score)
        trace.append(f"gate: score {score:.2f} < {MATCH_THRESHOLD:.2f} -> CLEAR (LLM not called) confidence={conf}")
        return result(disposition="CLEAR", confidence=conf, match_quality=deterministic_mq(reason),
                      risk=None, precedents=_precedents(prior), cited_case_ids=[],
                      rationale=f"CLEAR (not sent to the LLM). {reason} {note}", llm_called=False,
                      gate=GATE_BELOW_THRESHOLD, rule_applied="score_below_threshold", **_risk_fields(risk))

    # ---- 6. previously-cleared precedents ---------------------------------------------
    emb = history.cached_embedding(parsed.query_text, store.embedder)
    cleared = store.query_embedding(emb, CLEARED_K, where={"verdict": CLEARED_VERDICT})
    cleared_ids = {r.id for r in cleared}
    trace.append(f"rag: {len(cleared)} previously-cleared precedent(s): {', '.join(sorted(cleared_ids)) or '-'}")

    # ---- 7. one LLM call ----------------------------------------------------------------
    outcome = POLICY_OUTCOME[risk.rating]
    try:
        j: V3Judgement = llm.chat_json(*v3_prompt(case, comparison, risk, outcome, prior, cleared),
                                       V3Judgement, think=False)
    except Exception as e:                                        # noqa: BLE001
        trace.append(f"llm: failed ({type(e).__name__}) -> REVIEW")
        reason = f"REVIEW: the AI call failed ({type(e).__name__}); routed to human review."
        return result(disposition="REVIEW", confidence=0.0, match_quality=deterministic_mq(reason),
                      risk=_risk_classification(risk), precedents=_precedents(cleared + prior),
                      rationale=reason, llm_called=True, gate=GATE_AI_POLICY, rule_applied="ai_error",
                      **_risk_fields(risk))
    trace.append(f"llm: same_entity={j.same_entity} same_situation_as={j.same_situation_as} "
                 f"confidence={j.confidence}")

    # ---- 8. policy --------------------------------------------------------------------
    cited: list[str] = []
    if not j.same_entity:
        if confirmed:
            disp, rule = "REVIEW", "ai_not_same_but_prior_confirmed"
            why = ("the AI judged this a different entity, but this person was previously confirmed "
                   f"({', '.join(r.id for r in confirmed)}), so it is not auto-cleared")
            cited = [r.id for r in confirmed]
        else:
            disp, rule, why = "CLEAR", "ai_not_same_entity", "the AI judged this a different entity"
    elif risk.rating == "High":
        disp, rule, why = "FLAG", "policy_high_flag", "same entity and the listing is rated High"
    elif risk.rating == "Medium":
        disp, rule, why = "REVIEW", "policy_medium_review", "same entity and the listing is rated Medium"
    elif confirmed:
        disp, rule = "REVIEW", "low_but_prior_confirmed"
        why = f"rated Low, but this person was previously confirmed ({', '.join(r.id for r in confirmed)})"
        cited = [r.id for r in confirmed]
    elif j.same_situation_as and j.same_situation_as in cleared_ids:
        disp, rule = "CLEAR", "low_same_situation_as_cleared"
        why = f"rated Low and the same situation as previously cleared case {j.same_situation_as}"
        cited = [j.same_situation_as]
    else:
        disp, rule = "REVIEW", "low_no_matching_clearance"
        why = "rated Low, but no previously cleared case matches this situation"
        if j.same_situation_as:
            why += f" (the AI named {j.same_situation_as}, which was not among the cleared cases shown)"
    trace.append(f"policy: {rule} -> {disp}")
    mq = MatchQuality(level="High" if j.same_entity else "Low", is_match=j.same_entity,
                      agreeing_fields=agreeing, differing_fields=differing, rationale=j.reason)
    rationale = (f"{disp}: {why}. AI: {j.reason} Risk: {risk.rating} ({risk.summary()}). "
                 f"{_history_sentence(prior, confirmed)}")
    seen, precedents = set(), []
    for r in cleared + prior:
        if r.id not in seen:
            seen.add(r.id)
            precedents.append(r)
    return result(disposition=disp, confidence=j.confidence, match_quality=mq,
                  risk=_risk_classification(risk), precedents=_precedents(precedents),
                  cited_case_ids=cited, rationale=rationale, llm_called=True, gate=GATE_AI_POLICY,
                  rule_applied=rule, **_risk_fields(risk))
