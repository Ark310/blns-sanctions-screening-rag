# -*- coding: utf-8 -*-
"""10 cases to paste into Swagger (POST /match/local or /match/groq), built from Whitelist.xlsx
rows not used by test_cases.json -> validation/clients/swagger_cases/caseNN.json + README.md.
Picks are deterministic. Prints IDs and watchlist-side facts only."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pycountry                                                        # noqa: E402

from app import wl_db                                                   # noqa: E402
from app.comparison import build_comparison_trace                       # noqa: E402
from app.gateway2 import _COUNTRY_ALIASES, normalize_country            # noqa: E402
from app.ln_parser_v2 import parse_listing                              # noqa: E402
from app.matching import as_case                                        # noqa: E402
from app.pipeline import parse_case                                     # noqa: E402
from excel_to_whitelist import read_records                             # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "swagger_cases"
KNOWN = {c.alpha_3 for c in pycountry.countries} | set(_COUNTRY_ALIASES.values())
USED = {c["source"].split()[-1] for c in json.loads((HERE / "test_cases.json").read_text(encoding="utf-8"))}

records, _ = read_records(r"C:\path\to\Old State Backup\Downloads Backup\Whitelist.xlsx")
by_client = {}
for r in records:
    if r["Unique_ID"] not in USED:
        by_client.setdefault(r["ClientID"], []).append(r)


def score(rec):
    a = wl_db.to_alert(rec)
    return build_comparison_trace(as_case(a), parse_case(as_case(a))).deterministic_score


def fields(rec):
    return [f.strip() for f in rec["Screened_Fields"].split(",")], [v.strip() for v in rec["Screened_Values"].split(",")]


def simple(rec):
    f, v = fields(rec)
    return len(f) == len(v) and any("country" in x.lower() for x in f) and any("city" in x.lower() for x in f)


def listed(rec):
    p = parse_listing(rec["Matched_Details"])
    return p["addresses"][0] if p["recognised"] and p["addresses"] else None


def change(rec, **new):
    f, v = fields(rec)
    for i, name in enumerate(f):
        for kind, value in new.items():
            if kind in name.lower():
                v[i] = value
    return rec | {"Screened_Values": ",".join(v)}


def request(rec, uid, client=None):
    out = {k: rec[k] for k in ("ClientID", "Screened_Fields", "Screened_Values", "Database_Screened",
                               "Screened_Date", "Matched_Details")}
    return out | {"Unique_ID": uid, "ClientID": client or rec["ClientID"]}


def note_is(rec, pattern):
    return re.search(pattern, rec["Analyst_Allow_Reasoning"] or "", re.I)


def first(client, test):
    return next(r for r in by_client[client] if test(r))


cases = []


def add(rec, req, tests, expected, why):
    cases.append(dict(case=len(cases) + 1, client=req.get("ClientID"), tests=tests, expected=expected, why=why,
                      built_from=f"client {rec['ClientID']} record {rec['Unique_ID']}" if rec else "-", request=req))


# 1-2. Exact repeats, clients 1 and 2
for c in ("1", "2"):
    r = first(c, lambda r: simple(r) and listed(r))
    add(r, request(r, f"SW{len(cases) + 1:02d}"), "Exact repeat of a whitelisted alert under a new alert ID",
        "CLEAR (exact_repeat_whitelisted)", "Same client, Screened_Fields, Screened_Values and Matched_Details.")

# 3. Score below 0.80, client 3 (city changed so it is not an exact repeat)
r = first("3", lambda r: simple(r) and listed(r) and score(change(r, city="Testville")) < 0.70)
add(r, request(change(r, city="Testville"), "SW03"), "Weak match: customer and listing clearly differ",
    "CLEAR (score_below_threshold)", "Match score well below 0.80, so Python clears it without the AI.")

# 4. AI: reason still holds, client 1 ("NAMES DO NOT MATCH"; city changed)
r = first("1", lambda r: simple(r) and listed(r) and note_is(r, r"^\W*(names do not match|not a match in name)\W*$")
          and score(change(r, city="Testville")) >= 0.80)
add(r, request(change(r, city="Testville"), "SW04"), "Whitelisted customer hits the same listing from another city",
    "CLEAR (prior_adjudication_applicable)", "The analyst's reason - the names differ - still holds.")

# 5. AI: reason still holds, client 3 ("Large bank"; city changed)
r = first("3", lambda r: simple(r) and listed(r) and note_is(r, r"^\W*large\W*bank\W*$")
          and score(change(r, city="Testville")) >= 0.80)
add(r, request(change(r, city="Testville"), "SW05"), "A large bank whitelisted before, now from another city",
    "CLEAR (prior_adjudication_applicable)", "The analyst's reason - it is a large bank - still holds.")


# 6. AI: location reason no longer holds, client 2 ("Location Mismatch"; customer moved to the listed place)
def moved(r):
    p = listed(r)
    ours = wl_db.to_alert(r)["Entity_Country"]
    return (p and p[0] and ours and "," not in p[0] and "," not in (p[2] or "") and normalize_country(p[0]) in KNOWN
            and normalize_country(ours) != normalize_country(p[0]))


r = first("2", lambda r: simple(r) and note_is(r, r"^\W*location\W*mismatch\W*$") and moved(r)
          and score(change(r, country=listed(r)[0], city=listed(r)[2] or "Testville")) >= 0.80)
p6 = listed(r)
add(r, request(change(r, country=p6[0], city=p6[2] or "Testville"), "SW06"),
    "Whitelisted for a location mismatch - the customer is now in the listed country and city",
    "FLAG (prior_adjudication_not_applicable) - REVIEW also acceptable",
    f"The location reason no longer holds: customer and listing are now both in {p6[0]}.")

# 7. Client isolation: a client-3 whitelisted alert sent as client 2
names2 = {(wl_db.to_alert(r)["Entity_Name"] or "").lower() for r in by_client["2"]}
r = first("3", lambda r: simple(r) and listed(r) and (wl_db.to_alert(r)["Entity_Name"] or "").lower() not in names2
          and score(r) >= 0.80)
add(r, request(r, "SW07", client="2"), "A client-3 whitelisted alert sent as client 2",
    "REVIEW (no_similar_whitelisted)", "Client 2 may not use client 3's whitelist; as client 3 it would be an exact repeat.")

# 8-9. Entity Details NOT AVAILABLE (client 1 only): exact repeat, then changed
r = first("1", lambda r: wl_db.no_listing_details(r["Matched_Details"]) and len(fields(r)[0]) == len(fields(r)[1]) > 1)
add(r, request(r, "SW08"), "'Entity Details NOT AVAILABLE' - exact repeat of a whitelisted alert",
    "CLEAR (exact_repeat_whitelisted)", "Nothing to compare, but it is identical to a whitelisted alert.")
r = next(x for x in by_client["1"] if x is not r and wl_db.no_listing_details(x["Matched_Details"])
         and len(fields(x)[0]) == len(fields(x)[1]) > 1)
f, v = fields(r)
v[next(i for i, n in enumerate(f) if "name" not in n.lower())] = "Testville"
add(r, request(r | {"Screened_Values": ",".join(v)}, "SW09"),
    "'Entity Details NOT AVAILABLE' - customer details changed", "REVIEW (no_listing_details)",
    "Nothing to compare and not an exact repeat, so a human reviews.")

# 10. Missing ClientID - the custom error
r = first("2", lambda r: simple(r) and listed(r))
req = request(r, "SW10")
req.pop("ClientID")
add(None, req, "Request without a ClientID", "HTTP 400 {error_code: MISSING_CLIENT_ID}",
    "ClientID is required: whitelist records are only matched within the same client.")

OUT.mkdir(exist_ok=True)
for c in cases:
    (OUT / f"case{c['case']:02d}.json").write_text(json.dumps(c["request"], indent=1, ensure_ascii=False), encoding="utf-8")
(OUT / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
lines = ["# 10 Swagger test cases", "",
         "Open http://127.0.0.1:8000/docs, pick **POST /match/local** (or /match/groq), click **Try it out**, "
         "paste the whole content of a `caseNN.json` file into the request body and click **Execute**.", "",
         "| Case | File | Client | What it tests | Expected result | Why |", "|---|---|---|---|---|---|"]
lines += [f"| {c['case']} | case{c['case']:02d}.json | {c['client'] or '(none)'} | {c['tests']} | {c['expected']} | {c['why']} |"
          for c in cases]
(OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
for c in cases:
    p = parse_listing(c["request"]["Matched_Details"])
    print(f"case {c['case']:2} client {c['client'] or '-':4} {c['built_from']:28} listing: {(p['name'] or 'NOT AVAILABLE')[:35]:35} expected {c['expected']}")
print("written:", OUT)
