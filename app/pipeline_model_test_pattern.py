"""PATTERN model test: /adjudicate/modeltest/pattern-gpt-oss-20b.

  1. exact repeat of a whitelisted alert -> CLEAR; score < 0.80 -> CLEAR (unchanged gates);
  2. Python scores every past whitelisted alert on the ENTITY NAME only (the new alert's listed
     name against the whitelisted alert's listed name, name similarity both ways, the lower kept)
     and keeps the top 5;
  3. none at 90% or more -> REVIEW, no AI call;
  4. otherwise one AI call with the RAW XML_LISTING of the new alert and of each whitelisted alert
     (90%+), with the analysts' notes: does the new hit fit what the team whitelisted? CLEAR / REVIEW;
  5. a CLEAR must cite at least one entry shown, otherwise REVIEW.
"""
from app.comparison import build_comparison_trace, ofac_name_similarity
from app.ln_parser_v2 import parse_listing as v2_parse_listing
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists, auto_clear_confidence, explain_score
from app.pipeline_fastv4_3 import REPEAT_CONFIDENCE, WHITELISTED
from app.pipeline_model_test import TIMEOUT_S
from app.prompts_model_test_pattern import pattern_prompt
from models.adjudication import MatchQuality, ModelTestAdjudicationResult, V43Judgement
from rag.history import fingerprint_of_case, listing_fingerprint_of_case, name_from_search_fields

TOP = 5                  # best-scoring whitelisted alerts kept
PASS_MARK = 0.90         # entity-name similarity needed to go to the AI
NUM_CTX = 8192           # raw listings are longer than parsed facts

PATTERN_TESTS = {
    "pattern-gpt-oss-20b": dict(model="gpt-oss:20b", think="low",
                                label="PATTERN - gpt-oss 20B (low thinking): entity name 90%+, raw listings + notes"),
}


def _listed_names(case):
    names = [n for n in (case.xml_entity_name, case.xml_best_name, case.xml_full_name) if n]
    return names or [v2_parse_listing(case.xml_listing or "")["name"]]


def entity_name_similarity(a, b) -> float:
    """The engine's name similarity in both directions, the lower kept - so a short name is not 100%
    against a longer one just because all its words appear in it."""
    if not a or not b:
        return 0.0
    return min(ofac_name_similarity(a, b), ofac_name_similarity(b, a))


def top_entity_matches(case, history) -> list[dict]:
    """The top 5 past whitelisted alerts by entity-name similarity (best first), each with its score,
    raw XML_LISTING and analyst note."""
    listed = [n for n in _listed_names(case) if n]
    pool = {r.id: r for r in history.same_listing(listing_fingerprint_of_case(case))}
    for _, r in history.similar_listed(listed, 0.5):                 # candidates sharing a name word
        pool.setdefault(r.id, r)
    out = []
    for cid, r in pool.items():
        meta = r.metadata or {}
        if meta.get("verdict") != WHITELISTED:
            continue
        payload = history.alert_payload(cid) or {}
        past = [n for n in (meta.get("listed_name"), payload.get("entity_name"), payload.get("best_name"),
                            payload.get("full_name")) if n]
        score = max((entity_name_similarity(a, b) for a in listed for b in past), default=0.0)
        out.append(dict(id=cid, record=r, score=round(score, 4), listed=past[0] if past else "",
                        customer=name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value")),
                        their_fields=payload.get("search_fields_value") or "", listing=payload.get("listing") or "",
                        remarks=meta.get("remarks", "")))
    out.sort(key=lambda e: (-e["score"], e["id"]))
    return out[:TOP]


def group_entries(entries) -> list[dict]:
    """Entries with the same listing text and the same note merged into one (order kept)."""
    groups = {}
    for e in entries:
        key = (" ".join(e["listing"].lower().split()), " ".join((e["remarks"] or "").lower().split()))
        if key in groups:
            groups[key]["ids"].append(e["id"])
        else:
            groups[key] = dict(e, ids=[e["id"]])
    return list(groups.values())


def adjudicate_pattern_model_test(key, case, *, llm, store, history, settings) -> ModelTestAdjudicationResult:
    spec = PATTERN_TESTS[key]
    trace: list[str] = []
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    score = comparison.deterministic_score
    agreeing, differing = _field_lists(comparison)
    test = dict(key=key, label=spec["label"], model=spec["model"], think=spec["think"], num_ctx=NUM_CTX,
                prompt="pattern raw listings", top=TOP, pass_mark=PASS_MARK, prompt_text="", ai_called=False,
                ai_decision=None, ai_confidence=None, ai_cited=[], ai_reasoning=None, python_overrode=False, error=None,
                seconds_without_load=0.0, load_s=0.0, prompt_tokens=0, prompt_s=0.0, output_tokens=0, output_s=0.0,
                writing_s=0.0, attempts=0, thinking="", thinking_words=0, entity_scores=[])

    def result(disp, conf, rule, python_text, ai_text=None, entries=(), cited=(), llm_called=False):
        trace.append(f"outcome: {rule} -> {disp}")
        rationale = f"{disp}: {python_text}" + (f" AI: {ai_text}" if ai_text else "")
        test["python_overrode"] = bool(test["ai_decision"]) and disp != test["ai_decision"]
        return ModelTestAdjudicationResult(
            id=case.id, disposition=disp, confidence=conf,
            match_quality=MatchQuality(level="Low", is_match=False, agreeing_fields=agreeing,
                                       differing_fields=differing, rationale=rationale),
            risk=None, precedents=_precedents([e["record"] for e in entries]), cited_case_ids=list(cited),
            rationale=rationale, trace=trace, comparison_trace=comparison, llm_called=llm_called,
            gate=rule, rule_applied=rule,
            similar_whitelisted=[dict(case_id=e["id"], customer=e["customer"], listed_name=e["listed"],
                                      entity_name_score=e["score"], analyst_note=(e["remarks"] or "")[:400],
                                      relation=f"entity name {e['score']:.0%}", matched_on="entity name",
                                      name_score=e["score"], listed_score=e["score"]) for e in entries],
            python_reasoning=python_text, ai_reasoning=ai_text, model_test=test)

    repeats = [r for r in history.repeats(fingerprint_of_case(case)) if (r.metadata or {}).get("verdict") == WHITELISTED]
    if repeats:
        ids = [r.id for r in repeats]
        return result("CLEAR", REPEAT_CONFIDENCE, "exact_repeat_whitelisted",
                      f"Exact match to previously whitelisted alert(s) {', '.join(ids)}.", cited=ids)
    trace.append(f"score: {score:.2f}")
    if score < 0.80:
        return result("CLEAR", auto_clear_confidence(score), "score_below_threshold", explain_score(comparison))

    top = top_entity_matches(case, history)
    test["entity_scores"] = [dict(case_id=e["id"], listed=e["listed"], score=e["score"]) for e in top]
    passed = [e for e in top if e["score"] >= PASS_MARK]
    best = ", ".join(f"{e['id']} {e['listed']} {e['score']:.0%}" for e in top) or "none"
    if not passed:
        return result("REVIEW", 0.0, "no_entity_name_90",
                      f"Score {score:.2f} (>= 0.80). No whitelisted alert's entity name is 90% or more similar "
                      f"(top {TOP}: {best}).", entries=top)
    py_text = (f"Score {score:.2f} (>= 0.80). {len(passed)} whitelisted alert(s) with the entity name 90%+: "
               + ", ".join(f"{e['id']} ({e['listed']} {e['score']:.0%})" for e in passed) + ".")
    groups = group_entries(passed)
    system, user = pattern_prompt(case, groups)
    test.update(prompt_text=user, ai_called=True)
    try:
        j, info = llm.chat_json_traced(system, user, V43Judgement, model=spec["model"], think=spec["think"],
                                       num_ctx=NUM_CTX, timeout=TIMEOUT_S)
    except Exception as e:                                        # noqa: BLE001
        test["error"] = f"{type(e).__name__}: {e}"[:300]
        return result("REVIEW", 0.0, "ai_error", py_text + " The AI call failed; a human reviews.", entries=passed,
                      llm_called=True)
    test.update(ai_decision=j.decision, ai_confidence=j.confidence, ai_cited=list(j.cited_cases),
                ai_reasoning=j.reasoning, seconds_without_load=round(info["total_s"] - info["load_s"], 2),
                load_s=round(info["load_s"], 2), prompt_tokens=info["prompt_tokens"], prompt_s=round(info["prompt_s"], 2),
                output_tokens=info["output_tokens"], output_s=round(info["output_s"], 2),
                writing_s=round(max(0.0, info["total_s"] - info["load_s"] - info["prompt_s"]), 2),
                attempts=info["attempts"], thinking=info["thinking"], thinking_words=len(info["thinking"].split()))
    shown = {i for g in groups for i in g["ids"]}
    cited = [c for c in j.cited_cases if c in shown]
    if j.decision == "CLEAR" and cited:
        return result("CLEAR", j.confidence, "fits_whitelisted_pattern", py_text, ai_text=j.reasoning, entries=passed,
                      cited=cited, llm_called=True)
    if j.decision == "CLEAR":
        return result("REVIEW", j.confidence, "clear_without_valid_citation",
                      py_text + " The AI chose CLEAR but cited no entry it was shown.", ai_text=j.reasoning,
                      entries=passed, llm_called=True)
    return result("REVIEW", j.confidence, "does_not_fit_pattern", py_text, ai_text=j.reasoning, entries=passed,
                  llm_called=True)
