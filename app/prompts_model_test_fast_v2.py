"""Compact prompt v2 for the FAST model tests (/adjudicate/modeltest/fast5v2-<model>).

Same size as v1 (one line per fact and per case) but Python hands the model each past
case already judged, so a short think is enough. Nothing here changes any score:
  1. a "different name" reason is judged on whether the names CHANGED since the analyst
     cleared it - the same two names the analyst already judged different still hold;
  2. a "different location" reason is checked at the analyst's level (country / state /
     city) with our country read from the province when the country field is empty;
  3. a contradiction on our side (province in one country, country field another) is its
     own line, and makes every location reason undecidable;
  4. each case gets one verdict - STILL HOLDS / NO LONGER HOLDS / CAN'T TELL - with the
     deciding fact;
  5. two one-line worked examples in the instructions;
  6. the closest cases (same customer and same listing) first.
"""
from app.comparison import canonical_country
from app.ln_parser_v2 import parse_listing as v2_parse_listing
from app.prompts_model_test_fast import _key, our_country

FAST_V2_SYSTEM = (
    "Decide if a NEW watchlist hit can be cleared because the team cleared similar hits before. Python has "
    "already tested every past case's analyst reasons on the new hit and gives each case a verdict:\n"
    "- STILL HOLDS: every name / location reason is still true for the new hit.\n"
    "- NO LONGER HOLDS: a key fact changed against the clearance, or can no longer be confirmed (e.g. our "
    "customer is now in the listing's country, our side gives no location, or our customer's name now "
    "contains the whole listed name).\n"
    "- CAN'T TELL: one reason is open (e.g. our customer's name changed to another name, or a different "
    "business) - the reason lines say which.\n"
    "Decide from the CASE VERDICTS (the word after each case id), not from single reason lines:\n"
    "CLEAR = at least one case is STILL HOLDS; or a CAN'T TELL case where every other reason line HOLDS and "
    "the open one is clearly harmless (e.g. a different, unrelated customer name that is not the listed "
    "name). Cite that case.\n"
    "FLAG = every comparable case is NO LONGER HOLDS, or CAN'T TELL with the open reason not clearly harmless.\n"
    "REVIEW = no case is comparable.\n"
    "Examples: [A] STILL HOLDS (customer in Canada, listing in Burma) -> CLEAR, cite A. "
    "[B] NO LONGER HOLDS (customer now in Burma, same as the listing) -> FLAG. "
    "[C] CAN'T TELL (name changed to 'Northern Foods Ltd', location HOLDS) -> CLEAR, cite C.\n"
    'Answer ONLY with JSON: {"decision": "CLEAR"|"FLAG"|"REVIEW", "cited_cases": ["<case_id>"], '
    '"confidence": 0.0-1.0, "reasoning": "<at most 25 words, naming the deciding fact>"}'
)


def _norm(text) -> str:
    return _key(text).replace(",", " ")


def listing_places(case, trace) -> dict:
    """{'country': [...], 'state': [...], 'city': [...]} the listing names, from the v2 reader
    (every address), or from the comparison when the listing is not in LexisNexis form."""
    out = {"country": [], "state": [], "city": []}
    for country, state, city in v2_parse_listing(case.xml_listing or "")["addresses"]:
        for k, v in (("country", country), ("state", state), ("city", city)):
            if v and v not in out[k]:
                out[k].append(v)
    if not any(out.values()):
        rows = {r.field: r for r in trace.comparisons}
        for k, f in (("country", "address.country"), ("state", "address.state"), ("city", "address.city")):
            v = rows[f].candidate_value if f in rows else "unknown"
            if v != "unknown":
                out[k].append(v)
    return out


def _ours(trace) -> dict:
    rows = {r.field: r for r in trace.comparisons}
    val = lambda f: (rows[f].input_value if f in rows and rows[f].input_value != "unknown" else "")  # noqa: E731
    country, note = our_country(trace)
    return dict(name=val("name"), country="" if country == "not given" else country, country_note=note,
                state=val("address.state"), city=val("address.city"))


def _location_check(level, ours, places) -> tuple[str, str]:
    if ours["country_note"].startswith("CONTRADICTION"):
        return "CAN'T TELL", "our side contradicts itself on its country"
    level = level or "country"
    if level == "country":
        mine, theirs = ours["country"], places["country"]
        same = lambda a, b: canonical_country(a) == canonical_country(b)          # noqa: E731
    else:
        mine, theirs = ours["state" if level == "state" else "city"], places["state" if level == "state" else "city"]
        same = lambda a, b: _norm(a) == _norm(b) or _norm(a) in _norm(b) or _norm(b) in _norm(a)  # noqa: E731
    if not mine:
        # The analyst cleared because our customer was somewhere else; with no location on our
        # side that can no longer be confirmed.
        return "NOT CONFIRMED", f"our side gives no {level}, so the analyst's location reason cannot be confirmed"
    if not theirs:
        return "CAN'T TELL", f"the listing gives no {level}"
    if any(same(mine, t) for t in theirs):
        return "FAILS", f"{level} now the same: ours {mine} / listed {', '.join(theirs)}"
    return "HOLDS", f"{level} still different: ours {mine} / listed {', '.join(theirs)}"


# Legal forms and joining words left out when asking whether our customer's name now holds
# the whole listed name ("Asia Sun Trading Ltd" vs "ASIA SUN TRADING CO. LTD.").
_LEGAL_WORDS = {"co", "ltd", "limited", "company", "inc", "incorporated", "corp", "corporation", "pte", "llc",
                "plc", "sa", "gmbh", "the", "and", "of", "group", "holdings"}


def _words(name) -> set[str]:
    return {w for w in _norm(name).replace("&", " ").replace("-", " ").split() if w not in _LEGAL_WORDS}


def holds_whole_listed_name(ours_name, listed_name) -> bool:
    """Our customer's name contains every distinctive word of the listed name."""
    listed = _words(listed_name)
    return bool(listed) and listed <= _words(ours_name)


# Reasons Python checks; a case is STILL HOLDS only when every one of these HOLDS.
_KEY_REASONS = ("different name", "different location", "different date of birth", "deceased")


def judge_case(c, ours, places, now_listed) -> tuple[str, list[str]]:
    """(verdict, [reason line ...]) for one past case, from the reasons the AI read from its
    note when it was loaded (falls back to Python's phrase check when the note was never read)."""
    if c.get("reasons") is None:
        summary = c["check"]["summary"]
        verdict = {"holds": "STILL HOLDS", "fails": "NO LONGER HOLDS"}.get(c["check"]["result"], "CAN'T TELL")
        return verdict, [summary]
    lines, results = [], []
    names_unchanged = c["name_score"] >= 0.95 and c["listed_score"] >= 0.95
    for r in c["reasons"]:
        kind, level, detail = r.get("reason"), r.get("level") or "", r.get("detail") or ""
        if kind == "different name":
            if names_unchanged:
                res, why = "HOLDS", (f"same names the analyst already judged different (ours {ours['name']} / "
                                     f"listed {now_listed})")
            elif holds_whole_listed_name(ours["name"], now_listed):
                res, why = "FAILS", (f"our customer's name changed to {ours['name']}, which contains the whole "
                                     f"listed name {now_listed} (then ours {c.get('past_ours') or '?'})")
            else:
                res, why = "CAN'T TELL", (f"names changed since: then ours {c.get('past_ours') or '?'} / listed "
                                          f"{', '.join(c.get('past_listed') or []) or '?'}; now ours {ours['name']} / "
                                          f"listed {now_listed}")
        elif kind == "different location":
            res, why = _location_check(level, ours, places)
        elif kind in ("different date of birth", "deceased"):
            hit = next((x for x in c["check"]["checks"] if x["reason"].startswith(kind)), None)
            res = {"holds": "HOLDS", "fails": "FAILS"}.get(hit["result"], "CAN'T TELL") if hit else "CAN'T TELL"
            why = hit["detail"] if hit else "not checkable"
        else:
            res, why = "CAN'T TELL", "Python has no field for this"
        results.append((kind, res))
        lines.append(f"{kind}{f' ({level})' if level else ''} '{detail[:80]}': {res} - {why}")
    if not results:
        return "CAN'T TELL", ["the note gives no reason"]
    if any(res in ("FAILS", "NOT CONFIRMED") for _, res in results):
        return "NO LONGER HOLDS", lines
    key = [res for kind, res in results if kind in _KEY_REASONS]
    if key and all(res == "HOLDS" for res in key):
        return "STILL HOLDS", lines                       # an open business / other reason does not block
    return "CAN'T TELL", lines


def fast_v2_prompt(case, trace, cases) -> tuple[str, str]:
    ours, places = _ours(trace), listing_places(case, trace)
    now_listed = case.xml_entity_name or "?"
    country_line = (f"- Country: ours {ours['country'] or 'not given'}"
                    f"{' (' + ours['country_note'] + ')' if ours['country_note'] else ''} | listed "
                    f"{', '.join(places['country']) or 'unknown'}")
    facts = [f"- Name: ours {ours['name']} | listed {now_listed}",
             f"- Province/state: ours {ours['state'] or 'not given'} | listed {', '.join(places['state']) or 'unknown'}",
             f"- City: ours {ours['city'] or 'not given'} | listed {', '.join(places['city']) or 'unknown'}",
             country_line]
    if ours["country_note"].startswith("CONTRADICTION"):          # (decided by Python before any AI call)
        facts.append(f"- OUR SIDE CONTRADICTS ITSELF: {ours['country_note'][len('CONTRADICTION: '):]}")
    blocks = []
    for c in sorted(cases, key=lambda c: (not (c["name_score"] >= 0.95 and c["listed_score"] >= 0.95), c["id"])):
        verdict, lines = judge_case(c, ours, places, now_listed)
        c["v2_verdict"] = verdict                          # read back by the pipeline's final check
        blocks.append(f"[{c['id']}] {verdict} ({c['relation']})\n" + "\n".join(f"   - {x}" for x in lines))
    user = "NEW HIT\n" + "\n".join(facts) + "\n\nPAST CLEARED HITS\n" + "\n".join(blocks)
    return FAST_V2_SYSTEM, user
