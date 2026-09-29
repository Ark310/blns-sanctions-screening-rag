"""/adjudicate/fastv4.1: reuse the team's reasoning; the AI looks for evidence the
alert is OUR customer instead of asking "same person?".

  1. Parse; an exact repeat of a past alert -> the fastv3 pipeline (as fastv4).
  2. Direct precedents: past alerts on the same LexisNexis listing or for the same
     customer (as fastv4). They are used whatever the score.
  3. No direct precedent: score < 0.80 -> the fastv3 pipeline (score clear). Otherwise
     PATTERN precedents: the 5 most similar past decisions on other customers
     (cleared and confirmed), from the vector store.
  4. For every precedent, Python checks the analyst's written reason on THIS alert
     ("different location" -> do country/city/state differ now? etc.).
  5. Safety: a CONFIRMED decision for the same customer on the same listing -> never
     CLEAR: REVIEW, FLAG if High (no AI call).
  6. ONE LLM call, thinking off: evidence it is our customer? which past decision
     fits? does its reason apply?
  7. Policy:
       evidence it is our customer AND Python finds a
       matching DOB / ID / city / state              -> REVIEW, FLAG if High
       fitting past case CLEARED, reason holds        -> CLEAR   (Python check wins;
                                                                  AI only if not checkable)
       fitting past case CLEARED, reason fails        -> REVIEW (direct precedent); a similar
                                                         case on another customer that does
                                                         not fit is simply not used
       fitting DIRECT past case CONFIRMED             -> REVIEW, FLAG if High (a confirmed
                                                         case on another customer is not decisive)
       nothing fits, name + country only              -> Low CLEAR, Medium/High REVIEW
       nothing fits otherwise / AI failure            -> REVIEW
/fast, /fastv2, /fastv3 and /fastv4 are unchanged.
"""
from app.comparison import _POSITIVE_VERDICTS, build_comparison_trace
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists
from app.pipeline_fastv3 import MATCH_THRESHOLD, _risk_classification, _risk_fields, adjudicate_fastv3
from app.pipeline_fastv4 import CLEARED, REUSABLE, find_precedents, then_vs_now
from app.pipeline_merged import _screened_name
from app.prompts_v4_1 import v41_prompt
from app.reason_checks import check_reason
from app.risk_sources import assess_risk
from models.adjudication import FastV41AdjudicationResult, MatchQuality, V41Judgement
from rag.history import fingerprint_of_case

PATTERN_K = 5
_OTHER_FIELDS = ("address.city", "address.state", "dob", "id")
# Facts that can corroborate "this is our customer". A matching name and country
# alone never do: the AI's evidence_ours only counts when one of these agrees.
_CORROBORATING = {"dob": ("exact", "partial"), "id": ("exact",), "address.city": ("exact",),
                  "address.state": ("exact",)}


def corroborating_facts(comparison) -> list[str]:
    return [f"{r.field.split('.')[-1]}: {r.input_value} = {r.candidate_value}"
            for r in comparison.comparisons
            if r.field in _CORROBORATING and r.method != "not_evaluated" and r.result in _CORROBORATING[r.field]]


def _from_v3(v3, note, precedents):
    data = v3.model_dump()
    data["trace"] = [note] + data["trace"]
    return FastV41AdjudicationResult(**data, precedent_evidence=None, basis=None, evidence_ours=None,
                                     precedents_considered=[f"{p['id']} ({p['verdict']}, {p['relation']})"
                                                            for p in precedents])


def pattern_precedents(parsed, comparison, store, history) -> list[dict]:
    """The most similar past decisions on OTHER customers (cleared or confirmed)."""
    emb = history.cached_embedding(parsed.query_text, store.embedder)
    hits = store.query_embedding(emb, PATTERN_K, where={"verdict": {"$in": sorted(REUSABLE)}})
    now_name = _screened_name(comparison)
    out = []
    for r in hits:
        payload = history.alert_payload(r.id) or {}
        out.append(dict(id=r.id, verdict=(r.metadata or {}).get("verdict", ""), reusable=True,
                        relation="similar case, other customer", date=payload.get("file_date"),
                        remarks=(r.metadata or {}).get("remarks", ""), tags=(r.metadata or {}).get("tags", ""),
                        record=r, table=then_vs_now(comparison, now_name, payload) if payload else []))
    return out


def _name_only(comparison) -> bool:
    by = {r.field: r for r in comparison.comparisons if r.method != "not_evaluated"}
    return all(f not in by or by[f].result == "unknown" for f in _OTHER_FIELDS)


def adjudicate_fastv4_1(case, *, llm, store, history, settings) -> FastV41AdjudicationResult:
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
    confirmed_same_customer = [p["record"] for p in precedents if p["verdict"] in _POSITIVE_VERDICTS
                               and "same customer" in p["relation"]]
    risk = assess_risk(listing, confirmed_same_customer)
    trace.append(f"risk: {risk.rating} from {risk.summary()}")
    considered = [f"{p['id']} ({p['verdict']}, {p['relation']})" for p in precedents]
    high = risk.rating == "High"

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
        return FastV41AdjudicationResult(
            id=case.id, disposition=disp, confidence=conf, match_quality=mq, risk=_risk_classification(risk),
            precedents=_precedents([p["record"] for p in precedents]),
            cited_case_ids=[chosen["id"]] if chosen else [], rationale=text, trace=trace,
            comparison_trace=comparison, llm_called=llm_called, gate="precedent_" + basis, rule_applied=rule,
            precedent_evidence=ev, precedents_considered=considered, basis=basis,
            evidence_ours=j.evidence_ours if j else None, **_risk_fields(risk))

    # ---- safety: confirmed for the same customer on the same listing -> never clear ----
    locked = next((p for p in precedents if p["verdict"] in _POSITIVE_VERDICTS
                   and p["relation"] == "same listing and same customer"), None)
    if locked:
        disp = "FLAG" if high else "REVIEW"
        return result(disp, 0.0, "safety_confirmed_same_customer_and_listing",
                      f"{disp} (not sent to the LLM): this customer was previously CONFIRMED on this same listing "
                      f"(case {locked['id']}, {locked['verdict']}); a confirmed situation is never auto-cleared. "
                      f"Analyst: \"{(locked['remarks'] or '')[:200]}\"", chosen=locked, is_match=True,
                      llm_called=False)

    # ---- one LLM call ---------------------------------------------------------------
    try:
        j: V41Judgement = llm.chat_json(*v41_prompt(case, comparison, risk, precedents, basis),
                                        V41Judgement, think=False)
    except Exception as e:                                        # noqa: BLE001
        trace.append(f"llm: failed ({type(e).__name__})")
        return result("REVIEW", 0.0, "ai_error", f"REVIEW: the AI call failed ({type(e).__name__}).")
    trace.append(f"llm: evidence_ours={j.evidence_ours} closest_case={j.closest_case} "
                 f"reason_applies={j.reason_applies} confidence={j.confidence}")
    chosen = next((p for p in precedents if p["reusable"] and p["id"] == j.closest_case), None)
    flag_or_review = "FLAG" if high else "REVIEW"

    facts = corroborating_facts(comparison)
    if j.evidence_ours and facts:
        return result(flag_or_review, j.confidence, "ai_evidence_ours",
                      f"{flag_or_review}: evidence this is our customer ({'; '.join(facts)}). AI: {j.evidence}",
                      chosen=chosen, j=j, is_match=True)
    if j.evidence_ours:
        trace.append("policy: AI claimed evidence it is our customer, but Python found no matching "
                     "date of birth, ID, city or state -> claim not counted")
    if chosen and basis == "pattern" and chosen["verdict"] != CLEARED:
        # A confirmed decision about ANOTHER customer is not evidence about this one;
        # pattern cases are used to reuse "not our person" reasoning only.
        trace.append(f"policy: similar confirmed case {chosen['id']} is about another customer -> not decisive")
        chosen = None
    if chosen and chosen["verdict"] == CLEARED:
        check = chosen["check"]["result"]
        applies = check == "holds" or (check == "not_checkable" and j.reason_applies)
        kind = "direct" if basis == "direct" else "pattern"
        if not applies and kind == "pattern":
            trace.append(f"policy: similar case {chosen['id']} does not fit (its reason does not hold here)")
            chosen = None
    if chosen and chosen["verdict"] == CLEARED:
        if applies:
            return result("CLEAR", j.confidence, f"{kind}_cleared_reason_holds",
                          f"CLEAR: the analyst cleared {'this same situation' if kind == 'direct' else 'a similar case'} "
                          f"(case {chosen['id']}, {chosen['relation']}) and the reason holds here "
                          f"[{chosen['check']['summary']}]. Analyst: \"{(chosen['remarks'] or '')[:200]}\". AI: {j.evidence}",
                          chosen=chosen, j=j)
        return result("REVIEW", j.confidence, f"{kind}_cleared_reason_fails",
                      f"REVIEW: case {chosen['id']} was cleared, but its reason does not hold here "
                      f"[{chosen['check']['summary']}]. AI: {j.evidence}", chosen=chosen, j=j, is_match=True)
    if chosen:                                                  # confirmed
        return result(flag_or_review, j.confidence, f"{basis}_confirmed",
                      f"{flag_or_review}: the closest past decision was CONFIRMED (case {chosen['id']}, "
                      f"{chosen['verdict']}, {chosen['relation']}). Analyst: \"{(chosen['remarks'] or '')[:200]}\". "
                      f"AI: {j.evidence}", chosen=chosen, j=j, is_match=True)
    note = (" The AI's claim that this is our customer was not counted: no matching date of birth, ID, "
            "city or state." if j.evidence_ours else "")
    if _name_only(comparison):
        disp = "CLEAR" if risk.rating == "Low" else "REVIEW"
        return result(disp, j.confidence, "name_only_by_rating",
                      f"{disp}: only the name and country could be compared, no past decision fits, and the "
                      f"listing is rated {risk.rating}.{note} AI: {j.evidence}", j=j)
    return result("REVIEW", j.confidence, "no_precedent_fits",
                  f"REVIEW: no past decision fits this alert and there is more than a name to weigh.{note} AI: {j.evidence}",
                  j=j)
