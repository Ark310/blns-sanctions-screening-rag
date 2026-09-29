"""/adjudicate/fastv4.2: fastv4.1 with the policy rebuilt around the goal

  "If analysts said 'same name, not our person' -> treat it the same, don't ask for
   review. If a past case was a real match -> a human reviews."

Changes from fastv4.1 (steps 1-6 are identical: exact repeat / score gate via fastv3,
direct precedents, pattern precedents, Python reason checks, risk rating, one AI call
with the flipped question):

  Rule 1  ANY confirmed past case for this same customer, on any listing -> never
          CLEAR: REVIEW, FLAG if High. Decided in Python, no AI call.
  Rule 2  The AI's chosen past case is a direct CLEARANCE (same listing or same
          customer): Python's check of the analyst's reason decides -
            holds          -> CLEAR
            fails          -> REVIEW (what changed is shown)
            not checkable  -> CLEAR: follow the analyst
          unless Python-corroborated evidence says it is our customer (-> REVIEW / FLAG).
  Rule 3  A similar case on ANOTHER customer can CLEAR only a Low-rated listing;
          Medium/High -> REVIEW.
Everything else is as fastv4.1.
"""
from app.comparison import _POSITIVE_VERDICTS, build_comparison_trace
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists
from app.pipeline_fastv3 import MATCH_THRESHOLD, _risk_classification, _risk_fields, adjudicate_fastv3
from app.pipeline_fastv4 import CLEARED, find_precedents
from app.pipeline_fastv4_1 import _name_only, corroborating_facts, pattern_precedents
from app.prompts_v4_1 import v41_prompt
from app.reason_checks import check_reason
from app.risk_sources import assess_risk
from models.adjudication import FastV42AdjudicationResult, MatchQuality, V41Judgement
from rag.history import fingerprint_of_case


def _from_v3(v3, note, precedents):
    data = v3.model_dump()
    data["trace"] = [note] + data["trace"]
    return FastV42AdjudicationResult(**data, precedent_evidence=None, basis=None, evidence_ours=None,
                                     precedents_considered=[f"{p['id']} ({p['verdict']}, {p['relation']})"
                                                            for p in precedents])


def adjudicate_fastv4_2(case, *, llm, store, history, settings) -> FastV42AdjudicationResult:
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    direct = find_precedents(case, comparison, history)

    if history.repeats(fingerprint_of_case(case)):
        return _from_v3(adjudicate_fastv3(case, llm=llm, store=store, history=history, settings=settings),
                        "precedents: exact repeat -> fastv3 path", direct)
    basis = "direct" if any(p["reusable"] for p in direct) else None
    if basis is None and comparison.deterministic_score < MATCH_THRESHOLD:
        return _from_v3(adjudicate_fastv3(case, llm=llm, store=store, history=history, settings=settings),
                        "precedents: none direct, score < 0.80 -> fastv3 score clear", direct)
    precedents = direct if basis == "direct" else pattern_precedents(parsed, comparison, store, history) + \
        [p for p in direct if not p["reusable"]]
    basis = basis or "pattern"
    listing = case.xml_listing or ""
    for p in precedents:
        p["check"] = check_reason(p["remarks"], comparison, listing)

    trace = [f"comparison: deterministic_score={comparison.deterministic_score:.2f}",
             f"precedents ({basis}): " + (", ".join(f"{p['id']}={p['verdict']} [{p['check']['result']}]"
                                                    for p in precedents) or "none")]
    agreeing, differing = _field_lists(comparison)
    confirmed_same_customer = [p for p in precedents if p["verdict"] in _POSITIVE_VERDICTS
                               and "same customer" in p["relation"]]
    risk = assess_risk(listing, [p["record"] for p in confirmed_same_customer])
    trace.append(f"risk: {risk.rating} from {risk.summary()}")
    considered = [f"{p['id']} ({p['verdict']}, {p['relation']})" for p in precedents]
    flag_or_review = "FLAG" if risk.rating == "High" else "REVIEW"

    def result(disp, conf, rule, text, chosen=None, j=None, is_match=False, llm_called=True):
        ev = None
        if chosen:
            ev = dict(case_id=chosen["id"], verdict=chosen["verdict"], relation=chosen["relation"],
                      date=chosen["date"], analyst_remark=(chosen["remarks"] or "")[:400], tags=chosen["tags"],
                      python_reason_check=chosen["check"], reason_applies=j.reason_applies if j else None,
                      ai_evidence=j.evidence if j else None, then_vs_now=chosen["table"])
        trace.append(f"policy: {rule} -> {disp}")
        mq = MatchQuality(level="High" if is_match else "Low", is_match=is_match, agreeing_fields=agreeing,
                          differing_fields=differing, rationale=text)
        return FastV42AdjudicationResult(
            id=case.id, disposition=disp, confidence=conf, match_quality=mq, risk=_risk_classification(risk),
            precedents=_precedents([p["record"] for p in precedents]),
            cited_case_ids=[chosen["id"]] if chosen else [], rationale=text, trace=trace,
            comparison_trace=comparison, llm_called=llm_called, gate="precedent_" + basis, rule_applied=rule,
            precedent_evidence=ev, precedents_considered=considered, basis=basis,
            evidence_ours=j.evidence_ours if j else None, **_risk_fields(risk))

    # ---- Rule 1: a confirmed past case for this customer -> never clear (no AI) ------------
    if confirmed_same_customer:
        locked = next((p for p in confirmed_same_customer if p["relation"] == "same listing and same customer"),
                      confirmed_same_customer[0])
        return result(flag_or_review, 0.0, "rule1_confirmed_same_customer",
                      f"{flag_or_review} (not sent to the LLM): this customer was previously CONFIRMED "
                      f"(case {locked['id']}, {locked['verdict']}, {locked['relation']}); a customer with a "
                      f"confirmed match is never auto-cleared. Analyst: \"{(locked['remarks'] or '')[:200]}\"",
                      chosen=locked, is_match=True, llm_called=False)

    # ---- one LLM call --------------------------------------------------------------------
    try:
        j: V41Judgement = llm.chat_json(*v41_prompt(case, comparison, risk, precedents, basis),
                                        V41Judgement, think=False)
    except Exception as e:                                        # noqa: BLE001
        trace.append(f"llm: failed ({type(e).__name__})")
        return result("REVIEW", 0.0, "ai_error", f"REVIEW: the AI call failed ({type(e).__name__}).")
    trace.append(f"llm: evidence_ours={j.evidence_ours} closest_case={j.closest_case} "
                 f"reason_applies={j.reason_applies} confidence={j.confidence}")
    chosen = next((p for p in precedents if p["reusable"] and p["id"] == j.closest_case), None)

    facts = corroborating_facts(comparison)
    if j.evidence_ours and facts:
        return result(flag_or_review, j.confidence, "ai_evidence_ours",
                      f"{flag_or_review}: evidence this is our customer ({'; '.join(facts)}). AI: {j.evidence}",
                      chosen=chosen, j=j, is_match=True)
    note = (" The AI's claim that this is our customer was not counted: no matching date of birth, ID, "
            "city or state." if j.evidence_ours else "")
    if j.evidence_ours:
        trace.append("policy: AI claimed evidence it is our customer, but Python found no matching "
                     "date of birth, ID, city or state -> claim not counted")

    if chosen and basis == "pattern" and chosen["verdict"] != CLEARED:
        trace.append(f"policy: similar confirmed case {chosen['id']} is about another customer -> not decisive")
        chosen = None
    quote = lambda p: (p["remarks"] or "no remark")[:200]                # noqa: E731

    # ---- Rule 2: a direct clearance - Python's check decides, else follow the analyst ------
    if chosen and basis == "direct" and chosen["verdict"] == CLEARED:
        check = chosen["check"]["result"]
        if check == "fails":
            return result("REVIEW", j.confidence, "rule2_direct_cleared_reason_fails",
                          f"REVIEW: case {chosen['id']} was cleared, but its reason no longer holds here "
                          f"[{chosen['check']['summary']}]. Analyst: \"{quote(chosen)}\". AI: {j.evidence}",
                          chosen=chosen, j=j, is_match=True)
        why = ("the analyst's reason still holds here [" + chosen["check"]["summary"] + "]" if check == "holds"
               else "the analyst's reason cannot be checked on this alert, so the analyst's decision is followed")
        return result("CLEAR", j.confidence, f"rule2_direct_cleared_{check}",
                      f"CLEAR: the same situation was cleared before (case {chosen['id']}, {chosen['relation']}) "
                      f"and {why}; nothing shows this is our customer.{note} Analyst: \"{quote(chosen)}\". "
                      f"AI: {j.evidence}", chosen=chosen, j=j)
    if chosen and basis == "direct":                                  # confirmed, another customer
        return result(flag_or_review, j.confidence, "direct_confirmed",
                      f"{flag_or_review}: the closest past decision on this listing was CONFIRMED (case "
                      f"{chosen['id']}, {chosen['verdict']}, {chosen['relation']}). Analyst: \"{quote(chosen)}\". "
                      f"AI: {j.evidence}", chosen=chosen, j=j, is_match=True)

    # ---- Rule 3: a similar case on another customer clears only Low-rated listings --------
    if chosen and basis == "pattern":
        check = chosen["check"]["result"]
        fits = check == "holds" or (check == "not_checkable" and j.reason_applies)
        if fits and risk.rating == "Low":
            return result("CLEAR", j.confidence, "rule3_pattern_cleared_low",
                          f"CLEAR: analysts cleared a similar case on another customer (case {chosen['id']}) and "
                          f"the reason holds here [{chosen['check']['summary']}]; listing rated Low.{note} "
                          f"Analyst: \"{quote(chosen)}\". AI: {j.evidence}", chosen=chosen, j=j)
        if fits:
            return result("REVIEW", j.confidence, "rule3_pattern_cleared_not_low",
                          f"REVIEW: a similar case on another customer was cleared (case {chosen['id']}) and the "
                          f"reason holds here, but the listing is rated {risk.rating}; only Low-rated listings are "
                          f"cleared on another customer's precedent. AI: {j.evidence}", chosen=chosen, j=j)
        trace.append(f"policy: similar case {chosen['id']} does not fit (its reason does not hold here)")

    if _name_only(comparison):
        disp = "CLEAR" if risk.rating == "Low" else "REVIEW"
        return result(disp, j.confidence, "name_only_by_rating",
                      f"{disp}: only the name and country could be compared, no past decision fits, and the "
                      f"listing is rated {risk.rating}.{note} AI: {j.evidence}", j=j)
    return result("REVIEW", j.confidence, "no_precedent_fits",
                  f"REVIEW: no past decision fits this alert and there is more than a name to weigh.{note} "
                  f"AI: {j.evidence}", j=j)
