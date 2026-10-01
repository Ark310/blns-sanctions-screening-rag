"""/adjudicate/fastv4.5: fastv4.4 with step 5 changed to the LexisNexis side only.

Step 5 - candidates are past WHITELISTED alerts found
  (a) through the LexisNexis side: the matched listed name is similar (OFAC >= 0.80), or
  (b) through the meaning-based search of the whole case text (up to 20 results).
Our customer's (screened) name is NOT used to find cases; it is still scored and shown to
the AI for information. Up to 20 cases go to the AI: listed-name matches first (highest
listed-name score first), then meaning-search results (closest first). Each is labelled
with how it was found.
Every other step is fastv4.4's.
"""
from app.comparison import build_comparison_trace, ofac_name_similarity
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists, auto_clear_confidence, explain_score
from app.pipeline_fastv4 import then_vs_now
from app.pipeline_fastv4_3 import REPEAT_CONFIDENCE, SAME, SIMILAR, WHITELISTED, _listed_names, \
    reasons_not_holding
from app.pipeline_merged import _screened_name
from app.prompts_v4_5 import v45_prompt
from app.reason_checks import check_reason
from models.adjudication import FastV45AdjudicationResult, MatchQuality, V43Judgement
from rag.history import fingerprint_of_case, listing_fingerprint, listing_fingerprint_of_case, \
    name_from_search_fields

MAX_CASES = 20
VECTOR_K_V45 = 20
# 20 cases make a ~5,500-token prompt; the model default window is 4,096 tokens, which
# silently cut off the instructions. v4.5's call uses a 12,288-token window.
NUM_CTX = 12288


def similar_whitelisted_listing(case, parsed, comparison, store, history) -> list[dict]:
    our_name = _screened_name(comparison)
    now_listed = _listed_names(case)
    now_listing_fp = listing_fingerprint_of_case(case)
    pool, via_listed, via_meaning = {}, set(), {}
    for _, r in history.similar_listed(now_listed, SIMILAR):        # (a) LexisNexis side
        pool.setdefault(r.id, r)
        via_listed.add(r.id)
    emb = history.cached_embedding(parsed.query_text, store.embedder)
    for rank, r in enumerate(store.query_embedding(emb, VECTOR_K_V45, where={"verdict": WHITELISTED})):
        pool.setdefault(r.id, r)                                    # (b) meaning search
        via_meaning[r.id] = rank
    out = []
    for cid, r in pool.items():
        if (r.metadata or {}).get("verdict") != WHITELISTED:
            continue
        payload = history.alert_payload(cid) or {}
        past_name = name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value")) \
            or ((r.document or "").split("Screened party:")[-1].split(",")[0].strip())
        past_listed = [n for n in ((r.metadata or {}).get("listed_name"), payload.get("entity_name"),
                                   payload.get("best_name"), payload.get("full_name")) if n]
        name_score = ofac_name_similarity(our_name, past_name) if our_name and past_name else 0.0
        listed_score = max((ofac_name_similarity(a, b) for a in now_listed for b in past_listed), default=0.0)
        on_listed = cid in via_listed and listed_score >= SIMILAR
        on_meaning = cid in via_meaning
        if not (on_listed or on_meaning):
            continue
        matched_on = ("listed name + meaning search" if on_listed and on_meaning else
                      "listed name" if on_listed else "meaning search")
        same_listing = bool(payload) and listing_fingerprint(
            payload.get("entity_name"), payload.get("best_name"), payload.get("full_name"),
            payload.get("listing")) == now_listing_fp
        relation = ", ".join(x for x, ok in (("same customer", name_score >= SAME),
                                             ("identical listing", same_listing),
                                             ("same listed name", listed_score >= SAME and not same_listing)) if ok) \
            or ("similar listing" if on_listed else "reads alike (meaning search)")
        out.append(dict(id=cid, record=r, relation=relation, matched_on=matched_on, on_listed=on_listed,
                        meaning_rank=via_meaning.get(cid, 99),
                        name_score=round(name_score, 4), listed_score=round(listed_score, 4),
                        remarks=(r.metadata or {}).get("remarks", ""), tags=(r.metadata or {}).get("tags", ""),
                        date=payload.get("file_date"),
                        table=then_vs_now(comparison, our_name, payload) if payload else [],
                        check=check_reason((r.metadata or {}).get("remarks", ""), comparison, case.xml_listing or "",
                                           reasons=history.note_reasons(cid, (r.metadata or {}).get("remarks", "")))))
    out.sort(key=lambda c: (not c["on_listed"], -c["listed_score"] if c["on_listed"] else c["meaning_rank"], c["id"]))
    return out[:MAX_CASES]


def _public(c) -> dict:
    return dict(case_id=c["id"], relation=c["relation"], matched_on=c["matched_on"], name_score=c["name_score"],
                listed_score=c["listed_score"], analyst_note=(c["remarks"] or "")[:400], date=c["date"],
                python_reason_check=c["check"]["summary"], then_vs_now=c["table"])


def adjudicate_fastv4_5(case, *, llm, store, history, settings) -> FastV45AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    score = comparison.deterministic_score
    agreeing, differing = _field_lists(comparison)

    def result(disp, conf, rule, python_text, ai_text=None, cases=(), cited=(), llm_called=False):
        trace.append(f"outcome: {rule} -> {disp}")
        rationale = f"{disp}: {python_text}" + (f" AI: {ai_text}" if ai_text else "")
        return FastV45AdjudicationResult(
            id=case.id, disposition=disp, confidence=conf,
            match_quality=MatchQuality(level="Low", is_match=False, agreeing_fields=agreeing,
                                       differing_fields=differing, rationale=rationale),
            risk=None, precedents=_precedents([c["record"] for c in cases]), cited_case_ids=list(cited),
            rationale=rationale, trace=trace, comparison_trace=comparison, llm_called=llm_called,
            gate=rule, rule_applied=rule, similar_whitelisted=[_public(c) for c in cases],
            python_reasoning=python_text, ai_reasoning=ai_text)

    repeats = [r for r in history.repeats(fingerprint_of_case(case)) if (r.metadata or {}).get("verdict") == WHITELISTED]
    if repeats:
        ids = [r.id for r in repeats]
        trace.append("exact repeat of whitelisted alert(s): " + ", ".join(ids))
        return result("CLEAR", REPEAT_CONFIDENCE, "exact_repeat_whitelisted",
                      f"Exact match to previously whitelisted alert(s) {', '.join(ids)} - our side and the "
                      f"LexisNexis side are identical. Analyst note: "
                      f"\"{(repeats[0].metadata.get('remarks') or 'n/a')[:250]}\"", cited=ids)

    trace.append(f"score: {score:.2f}")
    if score < 0.80:
        return result("CLEAR", auto_clear_confidence(score), "score_below_threshold", explain_score(comparison))

    cases = similar_whitelisted_listing(case, parsed, comparison, store, history)
    trace.append("similar whitelisted: " + (", ".join(f"{c['id']} ({c['matched_on']} {c['name_score']:.2f}/"
                                                    f"{c['listed_score']:.2f})" for c in cases) or "none"))
    if not cases:
        return result("REVIEW", 0.0, "no_similar_whitelisted",
                      f"Score {score:.2f} is at or above 0.80 and no past whitelisted alert has a similar matched "
                      "listing (listed name >= 0.80) or reads alike in the meaning search, so this hit cannot be "
                      "assumed whitelistable.")

    py_text = (f"Score {score:.2f} (>= 0.80). {len(cases)} similar past whitelisted alert(s) found: " +
               "; ".join(f"{c['id']} ({c['matched_on']}; {c['relation']}; names {c['name_score']:.2f}/"
                         f"{c['listed_score']:.2f})" for c in cases) + ".")
    try:
        j: V43Judgement = llm.chat_json(*v45_prompt(case, comparison, cases), V43Judgement, think=False,
                                        num_ctx=NUM_CTX)
    except Exception as e:                                        # noqa: BLE001
        trace.append(f"llm: failed ({type(e).__name__})")
        return result("FLAG", 0.0, "ai_error", py_text + f" The AI call failed ({type(e).__name__}); "
                      "similar whitelisted cases exist, so a human confirms.", cases=cases, llm_called=True)
    shown = {c["id"] for c in cases}
    valid = [c for c in j.cited_cases if c in shown]
    trace.append(f"llm: decision={j.decision} cited={j.cited_cases} confidence={j.confidence}")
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
