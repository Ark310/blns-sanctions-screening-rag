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
import re

from app.comparison import canonical_country
from app.ln_parser_v2 import parse_listing as v2_parse_listing
from app.prompts_model_test_fast import PROVINCE_COUNTRY, _key, our_country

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


# Alternate names of the same country that the shared country list does not join. Used only in
# this endpoint's location check (the shared matching table is unchanged).
_SAME_COUNTRY = {"burma": "myanmar", "ivory coast": "cote d'ivoire", "cote divoire": "cote d'ivoire",
                 "czechia": "czech republic", "swaziland": "eswatini", "macedonia": "north macedonia",
                 "turkey": "turkiye", "holland": "netherlands", "the netherlands": "netherlands",
                 "east timor": "timor-leste", "cape verde": "cabo verde", "republic of china": "taiwan"}


def same_country(a, b) -> bool:
    def canon(x):
        c = canonical_country(x)
        return _SAME_COUNTRY.get(c, _SAME_COUNTRY.get(_key(x), c))
    return bool(a and b) and canon(a) == canon(b)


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
    if not out["country"]:
        for s in out["state"]:
            c = province_country(s)
            if c and c not in out["country"]:
                out["country"].append(c)
    return out


def province_country(province) -> str:
    """Country of a Canadian province / US state as LexisNexis or our side writes it (ON, B.C., Texas)."""
    return PROVINCE_COUNTRY.get(_key(province), "") or PROVINCE_COUNTRY.get(_key(str(province or "").replace(".", "")), "")


def _ours(trace) -> dict:
    rows = {r.field: r for r in trace.comparisons}
    val = lambda f: (rows[f].input_value if f in rows and rows[f].input_value != "unknown" else "")  # noqa: E731
    country, note = our_country(trace)
    return dict(name=val("name"), country="" if country == "not given" else country, country_note=note,
                state=val("address.state"), city=val("address.city"), dob=val("dob"))


def _ym(text):
    """(year, month or None) of a date as our side or LexisNexis writes it: 11/15/1978,
    1978-11-15, 1978-11-XX, 1978. Python's DOB scoring is not used or changed here; this only
    tells the model whether an analyst's 'different DOB' reason is still true."""
    s = str(text or "").strip()
    m = re.match(r"^(\d{4})(?:[-/.](\d{1,2}|XX))?", s, re.I)
    if m:
        return int(m.group(1)), (int(m.group(2)) if m.group(2) and m.group(2).isdigit() else None)
    m = re.match(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$", s)
    if m:                                       # month / day / year, as our side writes it
        return int(m.group(3)), int(m.group(1))
    return None


def _dob_check(ours_dob, listed_dobs):
    mine = _ym(ours_dob)
    theirs = [(d, _ym(d)) for d in listed_dobs if _ym(d)]
    if not mine or not theirs:
        return None
    for d, (y, mo) in theirs:
        if y == mine[0] and (mo is None or mine[1] is None or mo == mine[1]):
            return "FAILS", f"our DOB {ours_dob} now matches the listed DOB {d}"
    return "HOLDS", f"DOB still different: ours {ours_dob} / listed {', '.join(d for d, _ in theirs)}"


def _location_check(level, ours, places) -> tuple[str, str]:
    if ours["country_note"].startswith("CONTRADICTION"):
        return "CAN'T TELL", "our side contradicts itself on its country"
    level = level or "country"
    if level == "country":
        mine, theirs = ours["country"], places["country"]
        same = same_country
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
                "plc", "sa", "gmbh", "the", "and", "of"}


def _words(name) -> set[str]:
    return {w for w in _norm(name).replace("&", " ").replace("-", " ").split() if w not in _LEGAL_WORDS}


def holds_whole_listed_name(ours_name, listed_name) -> bool:
    """Our customer's name contains every distinctive word of the listed name."""
    listed = _words(listed_name)
    return bool(listed) and listed <= _words(ours_name)


def names_unchanged_since(c, ours_name, now_listed) -> bool:
    """Our customer's name and the listed name have the same words as when the case was cleared."""
    return (_words(ours_name) == _words(c.get("past_ours") or "") and bool(_words(ours_name))
            and any(_words(now_listed) == _words(p) for p in (c.get("past_listed") or [])))


def id_fields(fields, values) -> dict:
    """Street, postcode and DOB of a request or a stored alert, from its labelled search fields."""
    labels = [l.strip().lower() for l in (fields or "").split(",")]
    raw = values or ""
    vals = [v.strip() for v in raw.split("|" if "|" in raw else ",")]
    out = {}
    if len(labels) != len(vals):
        return out
    for l, v in zip(labels, vals):
        if not v:
            continue
        if "birth" in l or l == "dob":
            out.setdefault("dob", v)
        elif "post" in l or "zip" in l:
            out.setdefault("postcode", v)
        elif "address" in l or "street" in l:
            out.setdefault("street", v)
        elif "country" in l:
            out.setdefault("country", v)
        elif "province" in l or "state" in l:
            out.setdefault("state", v)
    return out


# Words that mark our customer as a company (with a declared entity type, or a legal form in the name).
_COMPANY_FORMS = {"inc", "incorporated", "ltd", "limited", "llc", "llp", "corp", "corporation", "co", "company", "plc",
                  "pte", "gmbh", "sa", "ag", "bv", "nv", "lp"}


def is_company(entity_type, name) -> bool:
    if (entity_type or "").lower() in ("company", "corporate", "corporation", "entity", "business"):
        return True
    return bool(set(_norm(name).replace("&", " ").split()) & _COMPANY_FORMS)


def identifiers_match(now: dict, then: dict, company: bool = False) -> str:
    """The identifier (besides the name) showing it is the same customer as when cleared, or ''.
    A company has no DOB and often reaches us without a street; for a company the same country
    (or the same province / state) is enough. A person needs a DOB, postcode or street."""
    if now.get("dob") and then.get("dob") and _ym(now["dob"]) and _ym(now["dob"]) == _ym(then["dob"]):
        return f"DOB {then['dob']}"
    flat = lambda x: re.sub(r"[^a-z0-9]", "", _norm(x))                     # noqa: E731
    if now.get("postcode") and then.get("postcode") and flat(now["postcode"]) == flat(then["postcode"]):
        return f"postcode {then['postcode']}"
    a, b = flat(now.get("street")), flat(then.get("street"))
    if a and b and (a == b or (min(len(a), len(b)) >= 6 and (a in b or b in a))):
        return f"street {then['street']}"
    if company:
        if now.get("country") and then.get("country") and same_country(now["country"], then["country"]):
            return f"country {then['country']}"
        if now.get("state") and then.get("state") and _norm(now["state"]) == _norm(then["state"]):
            return f"province/state {then['state']}"
    return ""


# Reasons Python checks; a case is STILL HOLDS only when every one of these HOLDS.
_KEY_REASONS = ("different name", "different location", "different date of birth", "deceased")


def judge_case(c, ours, places, now_listed, listed_dobs=()) -> tuple[str, list[str]]:
    """(verdict, [reason line ...]) for one past case, from the reasons the AI read from its
    note when it was loaded (falls back to Python's phrase check when the note was never read)."""
    if c.get("reasons") is None:
        summary = c["check"]["summary"]
        verdict = {"holds": "STILL HOLDS", "fails": "NO LONGER HOLDS"}.get(c["check"]["result"], "CAN'T TELL")
        return verdict, [summary]
    lines, results = [], []
    # Unchanged = the same words in both names as when the analyst cleared it (legal forms and
    # punctuation ignored). Decided on the words, not on the name score.
    names_unchanged = names_unchanged_since(c, ours["name"], now_listed)
    became_listed = _words(ours["name"]) == _words(now_listed) or (
        holds_whole_listed_name(ours["name"], now_listed)
        and not holds_whole_listed_name(c.get("past_ours") or "", now_listed))
    # The SAME CUSTOMER (not just the same name): the name AND a DOB, postcode or street as when
    # cleared. Only then do the analyst's points about the customer (DOB, business, ...) carry over.
    company = ours.get("company", False)
    same_id = identifiers_match(ours.get("ids") or {}, c.get("past_fields") or {}, company) if names_unchanged else ""
    same_customer = bool(same_id)
    not_proven = (("same name, but neither the country nor the street / postcode matches the company cleared then - "
                   "it may be a different company with the same name") if company else
                  ("same name, but no DOB, postcode or street matches the customer cleared then - it may be a "
                   "different customer with the same name"))
    if not names_unchanged and became_listed:
        return "NO LONGER HOLDS", [f"our customer's name changed from {c.get('past_ours') or '?'} to {ours['name']}, "
                                   f"which is the whole listed name {now_listed} - FAILS"]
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
            if res == "CAN'T TELL" and why.startswith("the listing gives no") and same_customer:
                # Same customer, same listing: the analyst already judged this listing's (missing)
                # location against this customer - nothing on either side has changed.
                res, why = "HOLDS", (f"same customer and same listing as when cleared; the listing still gives no "
                                     f"{level or 'country'} and ours is {ours['country'] or 'not given'}")
        elif kind == "different date of birth":
            checked = _dob_check(ours.get("dob"), listed_dobs)
            if checked:
                res, why = checked
            elif same_customer:
                res, why = "HOLDS", (f"same customer ({same_id}) and same listing as when cleared - the analyst's "
                                     "DOB comparison is about this customer and still applies")
            else:
                res, why = "CAN'T TELL", (not_proven if names_unchanged else "no date of birth to compare on this alert")
        elif kind == "deceased":
            hit = next((x for x in c["check"]["checks"] if x["reason"].startswith(kind)), None)
            res = {"holds": "HOLDS", "fails": "FAILS"}.get(hit["result"], "CAN'T TELL") if hit else "CAN'T TELL"
            why = hit["detail"] if hit else "not checkable"
        elif same_customer:
            res, why = "HOLDS", (f"same customer ({same_id}) and same listing as when cleared - the analyst's point "
                                 "is about this customer and still applies")
        else:
            res, why = "CAN'T TELL", (not_proven if names_unchanged else "Python has no field for this")
        results.append((kind, res))
        lines.append(f"{kind}{f' ({level})' if level else ''} '{detail[:80]}': {res} - {why}")
    if not results:
        return "CAN'T TELL", ["the note gives no reason"]
    if any(res in ("FAILS", "NOT CONFIRMED") for _, res in results):
        return "NO LONGER HOLDS", lines
    key = [res for kind, res in results if kind in _KEY_REASONS]
    if key and all(res == "HOLDS" for res in key):
        return "STILL HOLDS", lines                       # an open business / other reason does not block
    if not key and all(res == "HOLDS" for _, res in results):
        return "STILL HOLDS", lines                       # e.g. 'legitimate business', same customer confirmed
    return "CAN'T TELL", lines


def fast_v2_prompt(case, trace, cases) -> tuple[str, str]:
    ours, places = _ours(trace), listing_places(case, trace)
    ours["ids"] = id_fields(case.search_fields, case.search_fields_value)
    if ours["country"] and not ours["ids"].get("country"):
        ours["ids"]["country"] = ours["country"]               # our country read from the province
    ours["company"] = is_company(case.xml_entity_type, ours["name"])
    parsed_listing = v2_parse_listing(case.xml_listing or "")
    now_listed = case.xml_entity_name or parsed_listing["name"] or "?"
    country_line = (f"- Country: ours {ours['country'] or 'not given'}"
                    f"{' (' + ours['country_note'] + ')' if ours['country_note'] else ''} | listed "
                    f"{', '.join(places['country']) or 'unknown'}")
    facts = [f"- Name: ours {ours['name']} | listed {now_listed}",
             f"- Province/state: ours {ours['state'] or 'not given'} | listed {', '.join(places['state']) or 'unknown'}",
             f"- City: ours {ours['city'] or 'not given'} | listed {', '.join(places['city']) or 'unknown'}",
             country_line]
    if ours["dob"] or parsed_listing["dobs"]:
        facts.append(f"- Date of birth: ours {ours['dob'] or 'not given'} | listed "
                     f"{', '.join(parsed_listing['dobs']) or 'unknown'}")
    if ours["country_note"].startswith("CONTRADICTION"):          # (decided by Python before any AI call)
        facts.append(f"- OUR SIDE CONTRADICTS ITSELF: {ours['country_note'][len('CONTRADICTION: '):]}")
    blocks = []
    for c in sorted(cases, key=lambda c: (not (c["name_score"] >= 0.95 and c["listed_score"] >= 0.95), c["id"])):
        verdict, lines = judge_case(c, ours, places, now_listed, parsed_listing["dobs"])
        c["v2_verdict"] = verdict                          # read back by the pipeline's final check
        blocks.append(f"[{c['id']}] {verdict} ({c['relation']})\n" + "\n".join(f"   - {x}" for x in lines))
    user = "NEW HIT\n" + "\n".join(facts) + "\n\nPAST CLEARED HITS\n" + "\n".join(blocks)
    return FAST_V2_SYSTEM, user
