"""/adjudicate/fastv4: the team's own past decisions come first.

  1. Parse; exact repeat of a past alert is handled exactly as in fastv3.
  2. Precedents (SQLite): every past alert against the SAME LexisNexis listing
     (identical LexisNexis payload, spacing/case ignored) or for the SAME customer
     (OFAC name >= 0.95). Each carries the analyst's verdict and words and a
     THEN vs NOW field table computed in Python.
  3. No reusable precedent (none, or only 'unclear') -> the fastv3 pipeline decides.
  4. Otherwise - whatever the score - risk rating from the policy table, then ONE
     LLM call (thinking off): which past decision fits, and does its reason still hold?
  5. Precedent policy, in Python:
       closest past case CLEARED, reason still applies  -> CLEAR (any rating)
       closest past case CLEARED, reason no longer holds -> REVIEW (what changed)
       closest past case CONFIRMED                       -> REVIEW, FLAG if High
       no valid case chosen / AI failure                 -> REVIEW
     Every outcome carries the evidence: case, verdict, analyst words, THEN vs NOW,
     the AI's reasoning.
/fast, /fastv2 and /fastv3 are unchanged.
"""
from datetime import datetime

from app.comparison import (
    _POSITIVE_VERDICTS, _fold_diacritics, build_comparison_trace, ofac_name_similarity,
)
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists
from app.pipeline_fastv3 import _risk_classification, _risk_fields, adjudicate_fastv3
from app.pipeline_merged import _screened_name
from app.prompts_v4 import v4_prompt
from app.risk_sources import assess_risk
from models.adjudication import (
    CaseInput, FastV4AdjudicationResult, MatchQuality, V4Judgement,
)
from rag.history import fingerprint_of_case, listing_fingerprint_of_case, name_from_search_fields

CLEARED = "likely_not_match"
REUSABLE = _POSITIVE_VERDICTS | {CLEARED}
MAX_PRECEDENTS = 6
GATE_PRECEDENT = "precedent"

_TABLE_FIELDS = (("name", "Name"), ("address.country", "Country"), ("address.city", "City"),
                 ("address.state", "State"), ("dob", "Date of birth"))


def _side_values(trace, our_name=None) -> dict:
    """field label -> 'ours X / listed Y (result)' from a comparison trace."""
    by = {r.field: r for r in trace.comparisons}
    out = {}
    for field, label in _TABLE_FIELDS:
        r = by.get(field)
        ours = (our_name if field == "name" and our_name else (r.input_value if r else "unknown"))
        listed = r.candidate_value if r else "unknown"
        ours = "—" if ours in ("", "unknown") else ours
        listed = "—" if listed in ("", "unknown") else listed
        result = r.result if r and r.method != "not_evaluated" else ("not compared" if r else "—")
        out[label] = f"ours {ours} / listed {listed} ({result})"
    return out


def then_vs_now(now_trace, now_name, payload) -> list[dict]:
    """Field-by-field table: the past alert as analysed then, against this alert now."""
    past_case = CaseInput(search_fields=payload.get("search_fields"),
                          search_fields_value=payload.get("search_fields_value"),
                          xml_entity_name=payload.get("entity_name"), xml_best_name=payload.get("best_name"),
                          xml_full_name=payload.get("full_name"), xml_listing=payload.get("listing"))
    past_trace = build_comparison_trace(past_case, parse_case(past_case))
    past_name = name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value"))
    then, now = _side_values(past_trace, past_name), _side_values(now_trace, now_name)
    same = lambda a, b: _fold_diacritics(a).lower() == _fold_diacritics(b).lower()   # noqa: E731
    return [dict(field=label, then=then[label], now=now[label],
                 changed=not same(then[label], now[label])) for _, label in _TABLE_FIELDS]


def _date(s):
    try:
        return datetime.strptime(s or "", "%m/%d/%Y %I:%M:%S %p")
    except ValueError:
        return datetime.min


def find_precedents(case, comparison, history) -> list[dict]:
    """Past alerts on the same listing or for the same customer, most relevant first."""
    now_name = _screened_name(comparison)
    listing_hits = {r.id: r for r in history.same_listing(listing_fingerprint_of_case(case))}
    customer_hits = {r.id: r for r in history.same_entity(now_name)}
    out = []
    for cid in set(listing_hits) | set(customer_hits):
        r = listing_hits.get(cid) or customer_hits.get(cid)
        payload = history.alert_payload(cid) or {}
        past_name = name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value"))
        same_cust = cid in customer_hits or (past_name and ofac_name_similarity(now_name, past_name) >= 0.95)
        relation = ("same listing and same customer" if cid in listing_hits and same_cust else
                    "same listing, different customer" if cid in listing_hits else
                    "same customer, different listing")
        verdict = (r.metadata or {}).get("verdict", "")
        out.append(dict(id=cid, verdict=verdict, reusable=verdict in REUSABLE, relation=relation,
                        date=payload.get("file_date"), remarks=(r.metadata or {}).get("remarks", ""),
                        tags=(r.metadata or {}).get("tags", ""), record=r,
                        table=then_vs_now(comparison, now_name, payload) if payload else []))
    rank = {"same listing and same customer": 0, "same listing, different customer": 1,
            "same customer, different listing": 2}
    out.sort(key=lambda p: (not p["reusable"], rank[p["relation"]], -_date(p["date"]).timestamp()
                            if _date(p["date"]) != datetime.min else 0))
    # keep every confirmed case (they must never be hidden), then fill with the rest
    confirmed = [p for p in out if p["verdict"] in _POSITIVE_VERDICTS][:MAX_PRECEDENTS]
    rest = [p for p in out if p not in confirmed][:MAX_PRECEDENTS - len(confirmed)]
    return sorted(confirmed + rest, key=out.index)


def _evidence(p, j) -> dict:
    return dict(case_id=p["id"], verdict=p["verdict"], relation=p["relation"], date=p["date"],
                analyst_remark=(p["remarks"] or "")[:400], tags=p["tags"], reason_applies=j.reason_applies,
                ai_evidence=j.evidence, then_vs_now=p["table"])


def adjudicate_fastv4(case, *, llm, store, history, settings) -> FastV4AdjudicationResult:
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    precedents = find_precedents(case, comparison, history)
    reusable = [p for p in precedents if p["reusable"]]

    # Exact repeats and alerts with no reusable precedent: the fastv3 pipeline decides.
    if history.repeats(fingerprint_of_case(case)) or not reusable:
        v3 = adjudicate_fastv3(case, llm=llm, store=store, history=history, settings=settings)
        data = v3.model_dump()
        data["trace"] = (["precedents: none reusable -> fastv3 path"] if not reusable else
                         ["precedents: exact repeat -> fastv3 path"]) + data["trace"]
        return FastV4AdjudicationResult(**data, precedent_evidence=None,
                                        precedents_considered=[f"{p['id']} ({p['verdict']}, {p['relation']})"
                                                               for p in precedents])

    trace = [f"comparison: deterministic_score={comparison.deterministic_score:.2f}",
             "precedents: " + ", ".join(f"{p['id']}={p['verdict']} ({p['relation']})" for p in precedents)]
    agreeing, differing = _field_lists(comparison)
    confirmed_prior = [p["record"] for p in precedents if p["verdict"] in _POSITIVE_VERDICTS
                       and "same customer" in p["relation"]]
    risk = assess_risk(case.xml_listing, confirmed_prior)
    trace.append(f"risk: {risk.rating} from {risk.summary()}")
    considered = [f"{p['id']} ({p['verdict']}, {p['relation']})" for p in precedents]

    def result(disp, conf, rule, rationale, evidence=None, cited=(), is_match=False, llm_called=True):
        mq = MatchQuality(level="High" if is_match else "Low", is_match=is_match, agreeing_fields=agreeing,
                          differing_fields=differing, rationale=rationale)
        return FastV4AdjudicationResult(
            id=case.id, disposition=disp, confidence=conf, match_quality=mq,
            risk=_risk_classification(risk), precedents=_precedents([p["record"] for p in precedents]),
            cited_case_ids=list(cited), rationale=rationale, trace=trace, comparison_trace=comparison,
            llm_called=llm_called, gate=GATE_PRECEDENT, rule_applied=rule, precedent_evidence=evidence,
            precedents_considered=considered, **_risk_fields(risk))

    try:
        j: V4Judgement = llm.chat_json(*v4_prompt(case, risk, precedents), V4Judgement, think=False)
    except Exception as e:                                        # noqa: BLE001
        trace.append(f"llm: failed ({type(e).__name__}) -> REVIEW")
        return result("REVIEW", 0.0, "ai_error",
                      f"REVIEW: the AI call failed ({type(e).__name__}); routed to human review.")
    trace.append(f"llm: closest_case={j.closest_case} reason_applies={j.reason_applies} confidence={j.confidence}")

    chosen = next((p for p in reusable if p["id"] == j.closest_case), None)
    if chosen is None:
        why = ("the AI did not choose a past decision" if not j.closest_case else
               f"the AI named {j.closest_case}, which is not a reusable past decision it was shown")
        trace.append("policy: precedent_none_chosen -> REVIEW")
        return result("REVIEW", j.confidence, "precedent_none_chosen",
                      f"REVIEW: {why}. AI: {j.evidence}")

    ev = _evidence(chosen, j)
    quote = (chosen["remarks"] or "no remark")[:200]
    changed = [r["field"] for r in chosen["table"] if r["changed"]]
    if chosen["verdict"] == CLEARED:
        if j.reason_applies:
            disp, rule = "CLEAR", "precedent_cleared_reason_applies"
            text = (f"CLEAR: the same situation was cleared before (case {chosen['id']}, {chosen['relation']}) "
                    f"and the analyst's reason still applies. Analyst: \"{quote}\". AI: {j.evidence}")
        else:
            disp, rule = "REVIEW", "precedent_cleared_reason_changed"
            text = (f"REVIEW: case {chosen['id']} was cleared before, but the analyst's reason no longer holds"
                    f"{' (changed since then: ' + ', '.join(changed) + ')' if changed else ''}. "
                    f"Analyst: \"{quote}\". AI: {j.evidence}")
        trace.append(f"policy: {rule} -> {disp}")
        return result(disp, j.confidence, rule, text, ev, [chosen["id"]], is_match=disp != "CLEAR")
    disp = "FLAG" if risk.rating == "High" else "REVIEW"
    rule = "precedent_confirmed_high_flag" if disp == "FLAG" else "precedent_confirmed_review"
    text = (f"{disp}: this situation was previously CONFIRMED (case {chosen['id']}, {chosen['verdict']}, "
            f"{chosen['relation']}); listing rated {risk.rating}. Analyst: \"{quote}\". AI: {j.evidence}")
    trace.append(f"policy: {rule} -> {disp}")
    return result(disp, j.confidence, rule, text, ev, [chosen["id"]], is_match=True)
