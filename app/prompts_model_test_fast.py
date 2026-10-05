"""Compact prompt for the FAST model tests (/adjudicate/modeltest/fast5-<model>).

Aim: about 5 seconds per AI call. The model gets one line of facts per field and one
line per past case (the analyst's note and Python's check of each reason on the new
hit) instead of fastv4.4's full THEN vs NOW tables - Python has already done the
comparing, so the model only has to judge. Two facts Python adds that the models
missed before: our side's country read from the province when the country field is
empty, and a contradiction flag when the country field disagrees with the province.
"""
import unicodedata

# Province / state -> country, for reading our side's country from the address. Canada
# (where the customers are) and the US; extend by adding names.
_CANADA = ("alberta", "ab", "british columbia", "bc", "manitoba", "mb", "new brunswick", "nb",
           "newfoundland and labrador", "newfoundland", "nl", "port aurora", "ns", "ontario", "on",
           "prince edward island", "pe", "pei", "quebec", "qc", "saskatchewan", "sk", "northwest territories",
           "nt", "nunavut", "nu", "yukon", "yt")
_US = ("alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware", "florida",
       "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
       "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska",
       "nevada", "new hampshire", "new jersey", "new mexico", "new york", "north carolina", "north dakota", "ohio",
       "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota", "tennessee", "texas",
       "utah", "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming")
_US_CODES = ("al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id", "il", "in", "ia", "ks", "ky", "la",
             "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok",
             "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv", "wi", "wy", "dc",
             "district of columbia", "washington dc", "washington d c")
PROVINCE_COUNTRY = {**{s: "United States" for s in _US + _US_CODES}, **{p: "Canada" for p in _CANADA}}
_SAME_COUNTRY = {"canada": "canada", "can": "canada", "ca": "canada", "united states": "united states",
                 "usa": "united states", "us": "united states", "united states of america": "united states"}

FAST_SYSTEM = (
    "Decide if a NEW watchlist hit can be cleared because the team cleared similar hits before. A past "
    "clearance counts ONLY through its analyst reason, and only if that reason is still TRUE for the new hit; "
    "how many similar hits were cleared does not matter. Python has already checked each reason on the new hit "
    "(HOLDS / FAILS / NOT CHECKABLE) - use those results and the facts; a reason Python could not check (e.g. "
    "different business, or a country written as a province) you judge from the facts given.\n"
    "CLEAR = at least one case's reason is still true and nothing contradicts it.\n"
    "FLAG = the cases are comparable but no reason still holds (a key fact changed, e.g. our customer is now "
    "in the listing's country or at its address), or our side CONTRADICTS itself.\n"
    "REVIEW = no case is comparable.\n"
    'Answer ONLY with JSON: {"decision": "CLEAR"|"FLAG"|"REVIEW", "cited_cases": ["<case_id>"], '
    '"confidence": 0.0-1.0, "reasoning": "<at most 25 words, naming the deciding fact>"}'
)


def _key(text) -> str:
    folded = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    return " ".join(folded.lower().replace(".", " ").split())


def our_country(trace) -> tuple[str, str]:
    """(our side's country, a note): the country field, else the country of the province.
    The note says when the country was read from the province, or that the two disagree."""
    rows = {r.field: r for r in trace.comparisons}
    field = rows["address.country"].input_value if "address.country" in rows else ""
    field = "" if field == "unknown" else field
    province = rows["address.state"].input_value if "address.state" in rows else ""
    # "B.C." / "b.c" read as BC as well as "British Columbia"
    from_province = PROVINCE_COUNTRY.get(_key(province), "") or PROVINCE_COUNTRY.get(_key(province.replace(".", "")), "")
    if field and from_province and _SAME_COUNTRY.get(_key(field), _key(field)) != _key(from_province):
        return field, (f"CONTRADICTION: the country field says {field} but the province {province} is in "
                       f"{from_province}")
    if not field and from_province:
        return from_province, f"read from the province {province} (no country field)"
    return field or "not given", ""


def _facts(trace) -> str:
    rows = {r.field: r for r in trace.comparisons}
    country, note = our_country(trace)

    def line(field, label):
        r = rows.get(field)
        if not r:
            return None
        return f"- {label}: ours {r.input_value} | listed {r.candidate_value} | {r.result}"
    out = [line("name", "Name"), line("address", "Street"), line("address.city", "City"),
           line("address.state", "Province/state")]
    listed_country = rows["address.country"].candidate_value if "address.country" in rows else "unknown"
    out.append(f"- Country: ours {country} | listed {listed_country}" + (f" ({note})" if note else ""))
    return "\n".join(x for x in out if x)


def fast_prompt(case, trace, cases) -> tuple[str, str]:
    lines = [f"[{c['id']}] {c['relation']} | note: {(c['remarks'] or 'n/a')[:200]} | Python: {c['check']['summary']}"
             for c in cases]
    user = (f"NEW HIT (score {trace.deterministic_score:.2f})\n{_facts(trace)}\n\n"
            "PAST CLEARED HITS\n" + "\n".join(lines))
    return FAST_SYSTEM, user
