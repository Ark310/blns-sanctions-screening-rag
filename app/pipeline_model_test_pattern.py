"""PATTERN model test: /adjudicate/modeltest/pattern-gpt-oss-20b.

Pattern = the XML listing (the listed entity as the v2 reader maps it). Steps:
  1. exact repeat of a whitelisted alert -> CLEAR; score < 0.80 -> CLEAR (unchanged gates);
  2. every past whitelisting of the SAME listed entity, whoever the customer was: the identical
     XML_LISTING, or the identical listed name AND a similar XML_LISTING (see similar_listing) -
     the closest customer names first, at most 8; none -> REVIEW;
  3. the SAME customer (same name words) already whitelisted against this listed entity -> CLEAR,
     no AI call;
  4. otherwise one AI call on at most 4 groups of entries (identical customer + note merged): does
     the new hit fit the whitelisted pattern, and does the analysts' reasoning apply? CLEAR or REVIEW -
     no country / address / DOB checks;
  5. a CLEAR must cite at least one entry shown, otherwise REVIEW.
"""
import re

from app.comparison import build_comparison_trace, ofac_name_similarity
from app.ln_parser_v2 import parse_listing as v2_parse_listing
from app.pipeline import _precedents, parse_case
from app.pipeline_fastv2 import _field_lists, auto_clear_confidence, explain_score
from app.pipeline_fastv4_3 import REPEAT_CONFIDENCE, WHITELISTED
from app.pipeline_merged import _screened_name
from app.pipeline_model_test import TIMEOUT_S
from app.prompts_model_test_fast_v2 import _norm, _words, _ym, province_country, same_country
from app.prompts_model_test_pattern import pattern_prompt
from models.adjudication import MatchQuality, ModelTestAdjudicationResult, V43Judgement
from rag.history import fingerprint_of_case, listing_fingerprint_of_case, name_from_search_fields

MAX_ENTRIES = 8          # entries gathered
MAX_GROUPS = 4           # groups shown to the AI (identical customer + note merged)
NUM_CTX = 4096

PATTERN_TESTS = {
    "pattern-gpt-oss-20b": dict(model="gpt-oss:20b", think="low",
                                label="PATTERN - gpt-oss 20B (low thinking): whitelisted pattern of the listing + notes"),
}


def listing_details(listing) -> dict:
    """What identifies the listed entity, read from its XML_LISTING: the Reason line, streets, postal
    codes, cities, states, countries (a province gives its country), DOB years, aliases, ID numbers."""
    p = v2_parse_listing(listing or "")
    text = listing or ""
    reason = re.search(r"Reason:\s*(.*?)\s*Notes:", text, re.S)
    flat = lambda x: re.sub(r"[^a-z0-9]", "", _norm(x))                         # noqa: E731
    countries = {a[0] for a in p["addresses"] if a[0]} | {province_country(a[1]) for a in p["addresses"]
                                                           if a[1] and province_country(a[1])}
    return dict(
        reason={flat(reason.group(1))} - {""} if reason else set(),
        street={flat(s) for s in re.findall(r"Street \d:\s*(.*?)\s+(?:Street \d|City|State|Country|Postal Code):", text)} - {""},
        postcode={flat(s) for s in re.findall(r"Postal Code:\s*(.*?)\s*(?:AKA Listing|Address Type|Country:|City:|State:|-{5}|$)",
                                               text)} - {""},
        city={_norm(a[2]) for a in p["addresses"] if a[2]},
        state={_norm(a[1]) for a in p["addresses"] if a[1]},
        country=countries,
        year={_ym(d)[0] for d in p["dobs"] if _ym(d)},
        alias={" ".join(sorted(_words(a))) for a in p["aliases"]} - {""},
        id={flat(i) for i in p["ids"]} - {""})


def similar_listing(new_listing, past_listing) -> tuple[bool, str]:
    """Two XML_LISTINGs of the same listed name describe the same listed entity when nothing in them
    conflicts (countries, DOB years) and at least one detail is the same."""
    a, b = listing_details(new_listing), listing_details(past_listing)
    if a["country"] and b["country"] and not any(same_country(x, y) for x in a["country"] for y in b["country"]):
        return False, "countries differ"
    if a["year"] and b["year"] and not (a["year"] & b["year"]):
        return False, "DOB years differ"
    shared = [k for k in ("reason", "street", "postcode", "city", "state", "country", "year", "alias", "id")
              if (any(same_country(x, y) for x in a[k] for y in b[k]) if k == "country" else a[k] & b[k])]
    return (True, "same " + ", ".join(shared)) if shared else (False, "nothing in common to confirm")


def _listed_names(case):
    names = [n for n in (case.xml_entity_name, case.xml_best_name, case.xml_full_name) if n]
    return names or [v2_parse_listing(case.xml_listing or "")["name"]]


def pattern_entries(case, comparison, history) -> list[dict]:
    """Every past whitelisting of the same listed entity, closest customer name first."""
    listed = [n for n in _listed_names(case) if n]
    identical = {r.id: r for r in history.same_listing(listing_fingerprint_of_case(case))}
    pool = dict(identical)
    for _, r in history.similar_listed(listed, 0.5):                 # candidates; exact test below
        pool.setdefault(r.id, r)
    our_name = _screened_name(comparison)
    out = []
    for cid, r in pool.items():
        meta = r.metadata or {}
        if meta.get("verdict") != WHITELISTED:
            continue
        payload = history.alert_payload(cid) or {}
        past_listed = [n for n in (meta.get("listed_name"), payload.get("entity_name"), payload.get("best_name"),
                                   payload.get("full_name")) if n]
        if cid in identical:
            how = "identical listing"
        elif any(_words(a) == _words(b) for a in listed for b in past_listed) and payload.get("listing"):
            ok, why = similar_listing(case.xml_listing, payload["listing"])
            if not ok:
                continue
            how = f"same listed name, similar listing ({why})"
        else:
            continue
        customer = name_from_search_fields(payload.get("search_fields"), payload.get("search_fields_value"))
        out.append(dict(id=cid, record=r, customer=customer, remarks=meta.get("remarks", ""), how=how,
                        same_customer=bool(our_name and customer and _words(our_name) == _words(customer)),
                        their_fields=payload.get("search_fields_value") or "",
                        reasons=history.note_reasons(cid, meta.get("remarks", "")),
                        closeness=ofac_name_similarity(our_name, customer) if our_name and customer else 0.0))
    out.sort(key=lambda e: (-e["closeness"], e["id"]))
    return out[:MAX_ENTRIES]


def group_entries(entries) -> list[dict]:
    """Entries with the same customer and the same note, merged into one group (order kept)."""
    groups = {}
    for e in entries:
        key = (tuple(sorted(_words(e["customer"] or ""))), " ".join((e["remarks"] or "").lower().split()))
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
                prompt="pattern", max_cases=MAX_ENTRIES, prompt_text="", ai_called=False, ai_decision=None,
                ai_confidence=None, ai_cited=[], ai_reasoning=None, python_overrode=False, error=None,
                seconds_without_load=0.0, load_s=0.0, prompt_tokens=0, prompt_s=0.0, output_tokens=0, output_s=0.0,
                writing_s=0.0, attempts=0, thinking="", thinking_words=0)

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
            similar_whitelisted=[dict(case_id=e["id"], customer=e["customer"], analyst_note=(e["remarks"] or "")[:400],
                                      relation=e["how"], matched_on="listing", name_score=e["closeness"],
                                      listed_score=1.0) for e in entries],
            python_reasoning=python_text, ai_reasoning=ai_text, model_test=test)

    repeats = [r for r in history.repeats(fingerprint_of_case(case)) if (r.metadata or {}).get("verdict") == WHITELISTED]
    if repeats:
        ids = [r.id for r in repeats]
        return result("CLEAR", REPEAT_CONFIDENCE, "exact_repeat_whitelisted",
                      f"Exact match to previously whitelisted alert(s) {', '.join(ids)}.", cited=ids)
    trace.append(f"score: {score:.2f}")
    if score < 0.80:
        return result("CLEAR", auto_clear_confidence(score), "score_below_threshold", explain_score(comparison))

    entries = pattern_entries(case, comparison, history)
    if not entries:
        return result("REVIEW", 0.0, "no_whitelisted_pattern",
                      f"Score {score:.2f} (>= 0.80) and the team has not whitelisted this listed entity before.")
    py_text = (f"Score {score:.2f} (>= 0.80). The team whitelisted this listed entity {len(entries)} time(s) shown: "
               + ", ".join(f"{e['id']} ({e['customer'] or '?'})" for e in entries) + ".")
    same = [e for e in entries if e["same_customer"]]
    if same:
        # This very customer was already whitelisted against this listed entity - the pattern, settled.
        return result("CLEAR", 0.95, "same_customer_whitelisted_before",
                      py_text + f" This customer ({same[0]['customer']}) was already whitelisted against this listed "
                      f"entity ({', '.join(e['id'] for e in same)}): \"{(same[0]['remarks'] or '')[:160]}\"",
                      entries=entries, cited=[e["id"] for e in same])
    groups = group_entries(entries)[:MAX_GROUPS]
    system, user = pattern_prompt(case, groups)
    test.update(prompt_text=user, ai_called=True)
    try:
        j, info = llm.chat_json_traced(system, user, V43Judgement, model=spec["model"], think=spec["think"],
                                       num_ctx=NUM_CTX, timeout=TIMEOUT_S)
    except Exception as e:                                        # noqa: BLE001
        test["error"] = f"{type(e).__name__}: {e}"[:300]
        return result("REVIEW", 0.0, "ai_error", py_text + " The AI call failed; a human reviews.", entries=entries,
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
        return result("CLEAR", j.confidence, "fits_whitelisted_pattern", py_text, ai_text=j.reasoning, entries=entries,
                      cited=cited, llm_called=True)
    if j.decision == "CLEAR":
        return result("REVIEW", j.confidence, "clear_without_valid_citation",
                      py_text + " The AI chose CLEAR but cited no entry it was shown.", ai_text=j.reasoning,
                      entries=entries, llm_called=True)
    return result("REVIEW", j.confidence, "does_not_fit_pattern", py_text, ai_text=j.reasoning, entries=entries,
                  llm_called=True)
