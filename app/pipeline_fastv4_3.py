"""/adjudicate/fastv4.3: should we clear this hit, judged from how the team
whitelisted similar hits before (not "is this our customer?").

  1. Read the alert.
  2. Exact repeat: the whole alert - our side AND the LexisNexis side (spacing /
     case ignored, vendor scores and id left out) - identical to a past WHITELISTED
     alert -> CLEAR, done.
  3. Score.
  4. Score < 0.80 -> CLEAR, done (the points are listed). >= 0.80 -> step 5.
  5. Similar past WHITELISTED alerts: the screened name AND the matched listed name
     both the same or similar (OFAC name score >= 0.80 on each side). Candidates come
     from the name index and from a meaning-based search; up to 6 are kept, each with
     the analyst's note, a THEN vs NOW table and Python's check of the note.
     None found -> REVIEW, done (no AI).
  6. ONE AI call (thinking off): based on the listing and these whitelisted cases,
     should we clear this hit? CLEAR / FLAG / REVIEW, citing the cases relied on.
  7. A CLEAR stands only if it cites a whitelisted case that was shown; otherwise FLAG.
  8. Response: Python's reasoning + the AI's reasoning + the outcome.
Outcomes: CLEAR = safe to whitelist, FLAG = similar pattern but not sure,
REVIEW = no comparable whitelisted pattern. The risk table and confirmed past cases
are not used. /fast ... /fastv4.2 are unchanged.
"""
from app.comparison import build_comparison_trace, ofac_name_similarity
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists, auto_clear_confidence, explain_score
from app.pipeline_fastv4 import then_vs_now
from app.pipeline_merged import _screened_name
from app.prompts_v4_3 import v43_prompt
from app.reason_checks import check_reason
from models.adjudication import FastV43AdjudicationResult, MatchQuality, V43Judgement
from rag.history import fingerprint_of_case, listing_fingerprint, listing_fingerprint_of_case, \
    name_from_search_fields

WHITELISTED = "likely_not_match"
SIMILAR = 0.80
SAME = 0.95
MAX_CASES = 6
VECTOR_K = 10
REPEAT_CONFIDENCE = 0.99


def _listed_names(case) -> list[str]:
    return [n for n in (case.xml_entity_name, case.xml_best_name, case.xml_full_name) if n]


def similar_whitelisted(case, parsed, comparison, store, history) -> list[dict]:
    our_name = _screened_name(comparison)
    now_listed = _listed_names(case)
    now_listing_fp = listing_fingerprint_of_case(case)
    pool = {r.id: r for r in history.same_entity(our_name, threshold=SIMILAR)
            if (r.metadata or {}).get("verdict") == WHITELISTED}
    emb = history.cached_embedding(parsed.query_text, store.embedder)
    for r in store.query_embedding(emb, VECTOR_K, where={"verdict": WHITELISTED}):
        pool.setdefault(r.id, r)
    out = []
    for cid, r in pool.items():
        payload = history.alert_payload(cid) or {}
        past_name = name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value")) \
            or ((r.document or "").split("Screened party:")[-1].split(",")[0].strip())
        past_listed = [n for n in ((r.metadata or {}).get("listed_name"), payload.get("entity_name"),
                                   payload.get("best_name"), payload.get("full_name")) if n]
        name_score = ofac_name_similarity(our_name, past_name) if our_name and past_name else 0.0
        listed_score = max((ofac_name_similarity(a, b) for a in now_listed for b in past_listed), default=0.0)
        if name_score < SIMILAR or listed_score < SIMILAR:
            continue
        same_listing = bool(payload) and listing_fingerprint(
            payload.get("entity_name"), payload.get("best_name"), payload.get("full_name"),
            payload.get("listing")) == now_listing_fp
        relation = ", ".join(x for x, ok in (("same customer", name_score >= SAME),
                                             ("identical listing", same_listing),
                                             ("same listed name", listed_score >= SAME and not same_listing)) if ok) \
            or "similar customer and similar listing"
        out.append(dict(id=cid, record=r, relation=relation, name_score=round(name_score, 4),
                        listed_score=round(listed_score, 4), remarks=(r.metadata or {}).get("remarks", ""),
                        tags=(r.metadata or {}).get("tags", ""), date=payload.get("file_date"),
                        table=then_vs_now(comparison, our_name, payload) if payload else [],
                        check=check_reason((r.metadata or {}).get("remarks", ""), comparison, case.xml_listing or "",
                                           reasons=history.note_reasons(cid, (r.metadata or {}).get("remarks", "")))))
    out.sort(key=lambda c: (-(c["name_score"] + c["listed_score"]), c["id"]))
    return out[:MAX_CASES]


def reasons_not_holding(cases, cited) -> str | None:
    """A CLEAR stands only on a cited case whose analyst reason Python checked and found
    still HOLDS on this alert. None when one does; otherwise why the CLEAR becomes FLAG.
    A reason that FAILS, or a note with no reason Python can check, does not count."""
    by_id = {c["id"]: c for c in cases}
    if any(by_id[cid]["check"]["result"] == "holds" for cid in cited if cid in by_id):
        return None
    detail = "; ".join(f"{cid} ({by_id[cid]['check']['summary']})" for cid in cited if cid in by_id)
    return ("The AI chose CLEAR, but no cited case has an analyst reason that still holds on this alert: "
            f"{detail}. A human confirms.")


def _public(c) -> dict:
    return dict(case_id=c["id"], relation=c["relation"], name_score=c["name_score"], listed_score=c["listed_score"],
                analyst_note=(c["remarks"] or "")[:400], date=c["date"], python_reason_check=c["check"]["summary"],
                then_vs_now=c["table"])


def adjudicate_fastv4_3(case, *, llm, store, history, settings) -> FastV43AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    score = comparison.deterministic_score
    agreeing, differing = _field_lists(comparison)

    def result(disp, conf, rule, python_text, ai_text=None, cases=(), cited=(), llm_called=False):
        trace.append(f"outcome: {rule} -> {disp}")
        rationale = f"{disp}: {python_text}" + (f" AI: {ai_text}" if ai_text else "")
        return FastV43AdjudicationResult(
            id=case.id, disposition=disp, confidence=conf,
            match_quality=MatchQuality(level="Low", is_match=False, agreeing_fields=agreeing,
                                       differing_fields=differing, rationale=rationale),
            risk=None, precedents=_precedents([c["record"] for c in cases]), cited_case_ids=list(cited),
            rationale=rationale, trace=trace, comparison_trace=comparison, llm_called=llm_called,
            gate=rule, rule_applied=rule, similar_whitelisted=[_public(c) for c in cases],
            python_reasoning=python_text, ai_reasoning=ai_text)

    # ---- 2. exact repeat of a whitelisted alert ------------------------------------------
    repeats = [r for r in history.repeats(fingerprint_of_case(case)) if (r.metadata or {}).get("verdict") == WHITELISTED]
    if repeats:
        ids = [r.id for r in repeats]
        trace.append("exact repeat of whitelisted alert(s): " + ", ".join(ids))
        return result("CLEAR", REPEAT_CONFIDENCE, "exact_repeat_whitelisted",
                      f"Exact match to previously whitelisted alert(s) {', '.join(ids)} - our side and the "
                      f"LexisNexis side are identical. Analyst note: "
                      f"\"{(repeats[0].metadata.get('remarks') or 'n/a')[:250]}\"", cited=ids)

    # ---- 3-4. score ---------------------------------------------------------------------
    trace.append(f"score: {score:.2f}")
    if score < 0.80:
        return result("CLEAR", auto_clear_confidence(score), "score_below_threshold", explain_score(comparison))

    # ---- 5. similar past whitelisted alerts ----------------------------------------------
    cases = similar_whitelisted(case, parsed, comparison, store, history)
    trace.append("similar whitelisted: " + (", ".join(f"{c['id']} ({c['name_score']:.2f}/{c['listed_score']:.2f})"
                                                    for c in cases) or "none"))
    if not cases:
        return result("REVIEW", 0.0, "no_similar_whitelisted",
                      f"Score {score:.2f} is at or above 0.80 and no past whitelisted alert has both a similar "
                      "screened name and a similar matched listing (name score >= 0.80 on each side), so this "
                      "hit cannot be assumed whitelistable.")

    # ---- 6. one AI call -----------------------------------------------------------------------
    py_text = (f"Score {score:.2f} (>= 0.80). {len(cases)} similar past whitelisted alert(s) found: " +
               "; ".join(f"{c['id']} ({c['relation']}, names {c['name_score']:.2f}/{c['listed_score']:.2f})"
                         for c in cases) + ".")
    try:
        j: V43Judgement = llm.chat_json(*v43_prompt(case, comparison, cases), V43Judgement, think=False)
    except Exception as e:                                        # noqa: BLE001
        trace.append(f"llm: failed ({type(e).__name__})")
        return result("FLAG", 0.0, "ai_error", py_text + f" The AI call failed ({type(e).__name__}); "
                      "similar whitelisted cases exist, so a human confirms.", cases=cases, llm_called=True)
    shown = {c["id"] for c in cases}
    valid = [c for c in j.cited_cases if c in shown]
    trace.append(f"llm: decision={j.decision} cited={j.cited_cases} confidence={j.confidence}")

    # ---- 7. guard -----------------------------------------------------------------------------
    if j.decision == "CLEAR" and not valid:
        return result("FLAG", j.confidence, "clear_without_valid_citation",
                      py_text + " The AI chose CLEAR but did not cite a whitelisted case it was shown, so a human "
                      "confirms.", ai_text=j.reasoning, cases=cases, cited=valid, llm_called=True)
    why = reasons_not_holding(cases, valid) if j.decision == "CLEAR" else None
    if why:
        return result("FLAG", j.confidence, "clear_reason_does_not_hold", py_text + " " + why,
                      ai_text=j.reasoning, cases=cases, cited=valid, llm_called=True)
    rule = {"CLEAR": "similar_pattern_whitelistable", "FLAG": "similar_pattern_not_sure",
            "REVIEW": "no_comparable_pattern"}[j.decision]
    return result(j.decision, j.confidence, rule, py_text, ai_text=j.reasoning, cases=cases, cited=valid,
                  llm_called=True)
