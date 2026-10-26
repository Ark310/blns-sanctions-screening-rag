# -*- coding: utf-8 -*-
"""Build the 5 client test cases from Whitelist.xlsx -> validation/clients/test_cases.json.
Each case is a /match request plus what it tests and the expected disposition. Picks are
deterministic (first row in file order that fits). Prints IDs and watchlist-side facts only."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app import wl_db                                                   # noqa: E402
from app.comparison import build_comparison_trace                       # noqa: E402
from app.ln_parser_v2 import parse_listing                              # noqa: E402
from app.matching import as_case                                        # noqa: E402
from app.pipeline import parse_case                                     # noqa: E402
from app.gateway2 import _COUNTRY_ALIASES, normalize_country           # noqa: E402
from app.screened import parse_screened                                 # noqa: E402
from excel_to_whitelist import read_records                             # noqa: E402

import pycountry                                                        # noqa: E402

OUT = Path(__file__).resolve().parent / "test_cases.json"
KNOWN = {c.alpha_3 for c in pycountry.countries} | set(_COUNTRY_ALIASES.values())
records, _ = read_records(r"C:\path\to\Old State Backup\Downloads Backup\Whitelist.xlsx")
by_client = {}
for r in records:
    by_client.setdefault(r["ClientID"], []).append(r)
names_of = {c: {(parse_screened(r["Screened_Fields"], r["Screened_Values"])["name"] or "").lower() for r in rs}
            for c, rs in by_client.items()}


def score(rec):
    a = wl_db.to_alert(rec)
    return build_comparison_trace(as_case(a), parse_case(as_case(a))).deterministic_score


def fields(rec):
    return [f.strip() for f in rec["Screened_Fields"].split(",")], [v.strip() for v in rec["Screened_Values"].split(",")]


def with_values(rec, change):
    """rec with some Screened_Values replaced: change = {field kind: new value}."""
    f, v = fields(rec)
    for i, name in enumerate(f):
        for kind, new in change.items():
            if kind in name.lower() and i < len(v):
                v[i] = new
    return rec | {"Screened_Values": ",".join(v)}


def changed(rec):
    """rec with one customer value (not the name) changed, so it is not an exact repeat."""
    f, v = fields(rec)
    i = next(i for i, name in enumerate(f) if "name" not in name.lower())
    v[i] = "Testville"
    return rec | {"Screened_Values": ",".join(v)}


def alert(rec, uid, client=None):
    out = {k: rec[k] for k in ("ClientID", "Screened_Fields", "Screened_Values", "Database_Screened",
                               "Screened_Date", "Matched_Details")}
    return out | {"Unique_ID": uid, "ClientID": client or rec["ClientID"]}


def simple_layout(rec):
    f, v = fields(rec)
    return len(f) == len(v) and any("country" in x.lower() for x in f) and any("city" in x.lower() for x in f)


def has_listing(rec):
    p = parse_listing(rec["Matched_Details"])
    return p["recognised"] and p["addresses"]


cases = []

# 1. Exact repeat (client 3)
r1 = next(r for r in by_client["3"] if simple_layout(r) and has_listing(r))
cases.append(dict(case=1, tests="Exact repeat of a whitelisted alert, new alert ID", expected=["CLEAR"],
                  expected_rule="exact_repeat_whitelisted", source=f"client 3 record {r1['Unique_ID']}",
                  request=alert(r1, "TC1-9001")))

# 2. AI review, reason still holds (client 2): same customer + listing, another city; reason not about location
LOC = re.compile(r"countr|locat|city|address|reside|jurisdic", re.I)
# A reason the data can still confirm: the names differ (no DOB, occupation etc. is on our side).
FACT = re.compile(r"^\W*name\W*mismatch\W*$", re.I)
for r in by_client["2"]:
    note = r["Analyst_Allow_Reasoning"] or ""
    if not (simple_layout(r) and has_listing(r) and FACT.search(note) and not LOC.search(note)):
        continue
    new = with_values(r, {"city": "Testville"})
    if score(new) >= 0.80:
        r2, a2 = r, new
        break
cases.append(dict(case=2, tests="Whitelisted customer hits the same listing with a different city - the analyst's "
                                "reason (the names differ) still holds", expected=["CLEAR"],
                  expected_rule="prior_adjudication_applicable", source=f"client 2 record {r2['Unique_ID']}",
                  request=alert(a2, "TC2-9002")))

# 3. AI review, reason no longer holds (client 3): cleared for a country difference; customer now in the listed country
# Client 3 writes location reasons as "geo mismatch": use notes giving only that reason.
COUNTRY = re.compile(r"^\W*geo\W*mismatch\W*$", re.I)
for r in by_client["3"]:
    if not (simple_layout(r) and has_listing(r) and r["Analyst_Allow_Reasoning"]
            and COUNTRY.search(r["Analyst_Allow_Reasoning"])):
        continue
    listed = parse_listing(r["Matched_Details"])["addresses"][0]
    ours = wl_db.to_alert(r)["Entity_Country"]
    if not listed[0] or not ours or normalize_country(ours) == normalize_country(listed[0])             or "," in listed[0] or "," in (listed[2] or "")             or normalize_country(listed[0]) not in KNOWN:             # a comma would split it; "C" is no country
        continue
    new = with_values(r, {"country": listed[0], "city": listed[2] or "Testville"})
    if score(new) >= 0.80:
        r3, a3, c3 = r, new, listed[0]
        break
cases.append(dict(case=3, tests=f"Whitelisted because the country differed - the customer is now in the listed "
                                f"country ({c3}), so that reason no longer holds", expected=["FLAG", "REVIEW"],
                  expected_rule="prior_adjudication_not_applicable or manual_review_required",
                  source=f"client 3 record {r3['Unique_ID']}", request=alert(a3, "TC3-9003")))

# 4. Client isolation: a client-2 whitelisted alert sent as client 1 (customer unknown to client 1)
for r in by_client["2"]:
    name = (parse_screened(r["Screened_Fields"], r["Screened_Values"])["name"] or "").lower()
    if simple_layout(r) and has_listing(r) and name and name not in names_of["1"] and score(r) >= 0.80:
        r4 = r
        break
cases.append(dict(case=4, tests="A client-2 whitelisted alert sent as client 1 - client 1 may not use client 2's "
                                "whitelist (as client 2 it would be an exact repeat)", expected=["REVIEW"],
                  expected_rule="no_similar_whitelisted", source=f"client 2 record {r4['Unique_ID']}",
                  request=alert(r4, "TC4-9004", client="1")))

# 5. Entity Details NOT AVAILABLE, not an exact repeat (client 1 - the only client with such records)
r5 = next(r for r in by_client["1"] if wl_db.no_listing_details(r["Matched_Details"])
          and len(fields(r)[0]) == len(fields(r)[1]) > 1)
cases.append(dict(case=5, tests="'Entity Details NOT AVAILABLE' with changed customer details - nothing to compare, "
                                "not an exact repeat", expected=["REVIEW"], expected_rule="no_listing_details",
                  source=f"client 1 record {r5['Unique_ID']}", request=alert(changed(r5), "TC5-9005")))

OUT.write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
for c in cases:
    p = parse_listing(c["request"]["Matched_Details"])
    print(f"TC{c['case']} client {c['request']['ClientID']} | from {c['source']} | list {c['request']['Database_Screened']}"
          f" | listing: {p['name'] or 'NOT AVAILABLE'} | expected {'/'.join(c['expected'])}")
print("written:", OUT)
