"""FAST model tests: /adjudicate/modeltest/fast5-<model>. Target: about 5 s per AI call.

fastv4.4's steps (exact repeat -> CLEAR; score < 0.80 -> CLEAR; similar past whitelisted
cases; one AI call; CLEAR must cite a shown case whose analyst reason still holds), with:
  - at most 5 cases (fastv4.4: 10);
  - the compact prompt (app/prompts_model_test_fast.py): one line per field and per case;
  - a 4,096-token window, which keeps qwen3:8b entirely on the GPU;
  - short thinking: gpt-oss "low", qwen3:8b thinking off.
The response is the model tests' (model_test: the AI's own decision before Python's
checks, timings without load time).
"""
from app.comparison import build_comparison_trace
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists, auto_clear_confidence, explain_score
from app.pipeline_fastv4_3 import REPEAT_CONFIDENCE, WHITELISTED, reasons_not_holding
from app.pipeline_fastv4_4 import _public, similar_whitelisted_or
from app.pipeline_model_test import TIMEOUT_S
from app.prompts_model_test_fast import fast_prompt, our_country
from app.prompts_model_test_fast_v2 import fast_v2_prompt, id_fields, listing_places, same_country
from models.adjudication import MatchQuality, ModelTestAdjudicationResult, V43Judgement
from rag.history import fingerprint_of_case, name_from_search_fields

MAX_CASES = 5
# v2: below the 0.80 score, an alert is still not cleared on score when our customer is in the
# listing's country and the name (or alias) scores at least this.
SAME_COUNTRY_NAME_FLOOR = 0.65
NUM_CTX = 4096

FAST_TESTS = {
    "fast5-gpt-oss-20b-low": dict(model="gpt-oss:20b", think="low",
                                  label="FAST 5 cases - gpt-oss 20B (low thinking), compact prompt"),
    "fast5-qwen3-8b-nothink": dict(model="qwen3:8b", think=False,
                                   label="FAST 5 cases - Qwen3 8B (thinking off), compact prompt"),
    # v2: Python hands the model each case already judged (app/prompts_model_test_fast_v2.py).
    "fast5v2-gpt-oss-20b-low": dict(model="gpt-oss:20b", think="low", prompt="fast compact v2",
                                    build=fast_v2_prompt,
                                    label="FAST v2 5 cases - gpt-oss 20B (low thinking), pre-judged cases"),
}


def _with_past_names(cases, history):
    """Each case also carries the names at the time it was cleared and the reasons the AI read
    from its note (None when the note was never read) - used by the v2 prompt."""
    for c in cases:
        payload = history.alert_payload(c["id"]) or {}
        c["past_ours"] = name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value"))
        c["past_listed"] = [n for n in (payload.get("entity_name"), payload.get("best_name"), payload.get("full_name"))
                            if n]
        c["reasons"] = history.note_reasons(c["id"], c["remarks"] or "")
        c["past_fields"] = id_fields(payload.get("search_fields"), payload.get("search_fields_value"))
    return cases


def adjudicate_fast_model_test(key, case, *, llm, store, history, settings) -> ModelTestAdjudicationResult:
    spec = FAST_TESTS[key]
    trace: list[str] = []
    parsed = parse_case(case)
    comparison = build_comparison_trace(case, parsed)
    score = comparison.deterministic_score
    agreeing, differing = _field_lists(comparison)
    test = dict(key=key, label=spec["label"], model=spec["model"], think=spec["think"], num_ctx=NUM_CTX,
                prompt=spec.get("prompt", "fast compact"), max_cases=MAX_CASES, prompt_text="", ai_called=False, ai_decision=None, ai_confidence=None,
                ai_cited=[], ai_reasoning=None, python_overrode=False, error=None, seconds_without_load=0.0,
                load_s=0.0, prompt_tokens=0, prompt_s=0.0, output_tokens=0, output_s=0.0, writing_s=0.0,
                attempts=0, thinking="", thinking_words=0)

    def result(disp, conf, rule, python_text, ai_text=None, cases=(), cited=(), llm_called=False):
        trace.append(f"outcome: {rule} -> {disp}")
        rationale = f"{disp}: {python_text}" + (f" AI: {ai_text}" if ai_text else "")
        test["python_overrode"] = bool(test["ai_decision"]) and disp != test["ai_decision"]
        return ModelTestAdjudicationResult(
            id=case.id, disposition=disp, confidence=conf,
            match_quality=MatchQuality(level="Low", is_match=False, agreeing_fields=agreeing,
                                       differing_fields=differing, rationale=rationale),
            risk=None, precedents=_precedents([c["record"] for c in cases]), cited_case_ids=list(cited),
            rationale=rationale, trace=trace, comparison_trace=comparison, llm_called=llm_called,
            gate=rule, rule_applied=rule, similar_whitelisted=[_public(c) for c in cases],
            python_reasoning=python_text, ai_reasoning=ai_text, model_test=test)

    repeats = [r for r in history.repeats(fingerprint_of_case(case)) if (r.metadata or {}).get("verdict") == WHITELISTED]
    if repeats:
        ids = [r.id for r in repeats]
        return result("CLEAR", REPEAT_CONFIDENCE, "exact_repeat_whitelisted",
                      f"Exact match to previously whitelisted alert(s) {', '.join(ids)}.", cited=ids)
    trace.append(f"score: {score:.2f}")
    v2 = spec.get("build") is fast_v2_prompt
    held_back = False
    if score < 0.80 and v2:
        # Do not clear on score alone when our customer is in the listing's own country and the name is
        # at least partly similar: a low name score is not enough to clear that (name scoring unchanged).
        mine = our_country(comparison)[0]
        name_pts = max((r.score_contribution for r in comparison.comparisons if r.field in ("name", "alias")),
                       default=0.0)
        if name_pts >= SAME_COUNTRY_NAME_FLOOR and any(same_country(mine, c)
                                                       for c in listing_places(case, comparison)["country"]):
            held_back = True
            trace.append(f"score {score:.2f} < 0.80 but our country ({mine}) is the listing's - not cleared on score")
    if score < 0.80 and not held_back:
        return result("CLEAR", auto_clear_confidence(score), "score_below_threshold", explain_score(comparison))

    cases = _with_past_names(similar_whitelisted_or(case, parsed, comparison, store, history)[:MAX_CASES], history)
    if not cases:
        return result("REVIEW", 0.0, "no_similar_whitelisted",
                      f"Score {score:.2f} is at or above 0.80 and no past whitelisted alert is similar.")
    py_text = (f"Score {score:.2f} ({'below 0.80, but our customer is in the listing' + chr(39) + 's country' if held_back else '>= 0.80'}). "
               f"{len(cases)} similar past whitelisted alert(s): " +
               "; ".join(f"{c['id']} ({c['relation']})" for c in cases) + ".")
    contradiction = our_country(comparison)[1]
    if v2 and contradiction.startswith("CONTRADICTION"):
        # Our own data disagrees with itself: no past clearance can be relied on until a human
        # resolves it. Decided here, every time - no AI call.
        return result("FLAG", 0.95, "our_side_contradicts_itself",
                      py_text + f" {contradiction[len('CONTRADICTION: '):].capitalize()} - our side contradicts "
                      "itself, so a human resolves it before any past clearance is relied on.", cases=cases)
    system, user = spec.get("build", fast_prompt)(case, comparison, cases)
    test["prompt_text"] = user
    if v2 and all(c.get("v2_verdict") == "NO LONGER HOLDS" for c in cases):
        # Every past clearance has a reason that is no longer true for this alert - nothing left for the
        # model to weigh. Decided here, every time - no AI call.
        return result("FLAG", 0.95, "all_cases_no_longer_hold",
                      py_text + " Every similar past clearance NO LONGER HOLDS for this alert (a key fact changed), "
                      "so a human confirms.", cases=cases)
    test["ai_called"] = True
    try:
        j, info = llm.chat_json_traced(system, user, V43Judgement, model=spec["model"],
                                       think=spec["think"], num_ctx=NUM_CTX, timeout=TIMEOUT_S)
    except Exception as e:                                        # noqa: BLE001
        test["error"] = f"{type(e).__name__}: {e}"[:300]
        trace.append(f"llm: failed ({type(e).__name__})")
        return result("FLAG", 0.0, "ai_error", py_text + " The AI call failed; a human confirms.", cases=cases,
                      llm_called=True)
    writing_s = info["total_s"] - info["load_s"] - info["prompt_s"]
    test.update(ai_decision=j.decision, ai_confidence=j.confidence, ai_cited=list(j.cited_cases),
                ai_reasoning=j.reasoning, seconds_without_load=round(info["total_s"] - info["load_s"], 2),
                load_s=round(info["load_s"], 2), prompt_tokens=info["prompt_tokens"],
                prompt_s=round(info["prompt_s"], 2), output_tokens=info["output_tokens"],
                output_s=round(info["output_s"], 2), writing_s=round(max(0.0, writing_s), 2),
                attempts=info["attempts"], thinking=info["thinking"], thinking_words=len(info["thinking"].split()))
    trace.append(f"llm: decision={j.decision} cited={j.cited_cases} confidence={j.confidence}")
    shown = {c["id"] for c in cases}
    valid = [c for c in j.cited_cases if c in shown]
    if j.decision == "CLEAR" and not valid:
        return result("FLAG", j.confidence, "clear_without_valid_citation",
                      py_text + " The AI chose CLEAR but cited no case it was shown.", ai_text=j.reasoning,
                      cases=cases, llm_called=True)
    if v2:
        # v2: a CLEAR must cite a case Python judged STILL HOLDS, or a CAN'T TELL case the model judged.
        backed = [cid for cid in valid if next(c for c in cases if c["id"] == cid).get("v2_verdict")
                  in ("STILL HOLDS", "CAN'T TELL")]
        why = None if j.decision != "CLEAR" or backed else (
            "The AI chose CLEAR, but every case it cited NO LONGER HOLDS. A human confirms.")
    else:
        why = reasons_not_holding(cases, valid) if j.decision == "CLEAR" else None
    if why:
        return result("FLAG", j.confidence, "clear_reason_does_not_hold", py_text + " " + why, ai_text=j.reasoning,
                      cases=cases, cited=valid, llm_called=True)
    rule = {"CLEAR": "similar_pattern_whitelistable", "FLAG": "similar_pattern_not_sure",
            "REVIEW": "no_comparable_pattern"}[j.decision]
    return result(j.decision, j.confidence, rule, py_text, ai_text=j.reasoning, cases=cases, cited=valid,
                  llm_called=True)
