# -*- coding: utf-8 -*-
"""Rebuild the 101-alert test pack (Runs 6-7) into pack101.json - kept here, not in a temp folder.

  A*      Asia Trading alerts (test addresses) against the 5 Asia listings in the history.
  R*      real alerts from '1000 Whitelisted.xlsx' (held out of the history) and variants of them.
  W*      30 random held-out whitelisted alerts (Run 7).
  M*      'Matches' sheet customers paired with a same-name listing (answer UNKNOWN).
  T*      Test Pack 2 alerts with an answer (T46-T50 built like M*: UNKNOWN).
Every alert is checked against the our-side values recorded in the Run 7 results file.
Real data - local use only."""
import collections
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:/path/to/blns-sanctions-screening-rag"
sys.path.insert(0, ROOT)
import openpyxl                                                            # noqa: E402
from app.ln_parser_v2 import parse_listing as v2                          # noqa: E402
from rag.history import name_from_search_fields                           # noqa: E402

DB = sqlite3.connect(ROOT + "/storage/history.db")
WL = r"C:/path/to/Match Testing/1000 Whitelisted.xlsx"
TP2 = r"C:/path/to/Match Testing/Test Pack 2.xlsx"
RUN7 = (r"C:/path/to/Model Tests/Run 7 - 101-alert pack (random real data)/"
        r"fast5v2-gpt-oss-20b-low - 101 alerts (full payloads).xlsx")

# ---------------------------------------------------------------- Asia Trading ----------
ASIA = {cid: DB.execute("select listing, entity_name from alerts where case_id=?", (cid,)).fetchone()
        for cid in ("9008586", "9008585", "9008584", "9008583", "9008582")}
BEN = ["Beneficiary Name", "Beneficiary Address 1", "Beneficiary Country", "Beneficiary City",
       "Beneficiary Post Code", "Beneficiary Province"]
NAME = ["Name", "Street Address", "Country", "City", "Post Code", "Province"]
PERSON = ["Name", "Street Address", "Country", "City", "Post Code", "Province", "Date of Birth"]


def A(key, body, expected, title, source):
    return dict(key=key, body=body, expected=expected, title=title, source=source)


def asia(no, layout, values, listing_of, expected, title):
    labels = BEN if layout == "ben" else NAME
    pairs = [(l, v) for l, v in zip(labels, values) if v]
    listing, entity = ASIA[listing_of]
    return A(f"A{no:02}" if no < 100 else f"A{no}", dict(
        id=f"MT-{no}", search_fields=",".join(l for l, _ in pairs), search_fields_value=",".join(v for _, v in pairs),
        xml_entity_name=entity, xml_listing=listing), expected, title, "Asia Trading (test addresses)")


NC = "not CLEAR"
ASIA_ALERTS = [
    asia(10, "ben", ["Asia Trading", "2750 Ingleton Ave", "Burma", "Burnaby", "V5C 5X4", "British Columbia"], "9008586", NC,
         "Contradiction: Burnaby BC with country Burma vs ASIA SUN TRADING (Burma)"),
    asia(6, "ben", ["Asia Trading", "Bo Cho Quarter", "Burma", "Bahan", "", "Yangon Region"], "9008586", NC,
         "Customer now in Bahan, Burma"),
    asia(7, "name", ["Asia Trading", "UBC Tower Bo Cho Quarter", "Myanmar", "Bahan", "", "Yangon Region"], "9008585", NC,
         "Customer now at the listing's building, Myanmar"),
    asia(1, "name", ["Asia Trading", "8800 Odlin Cres", "", "Richmond", "V6X 3Z7", "British Columbia"], "9008586", "CLEAR",
         "BC customer vs ASIA SUN TRADING (Burma)"),
    asia(2, "ben", ["Asia Trading", "4500 Kingsway", "", "Burnaby", "V5H 2A9", "British Columbia"], "9008585", "CLEAR",
         "BC customer vs Asia Sun Trading (Myanmar)"),
    asia(5, "ben", ["Asia Trading", "1200 Kingsway", "", "Vancouver", "V5V 3C9", "British Columbia"], "9008582", "CLEAR",
         "BC customer vs EAST ASIA TRADING (China / Marshall Islands)"),
    asia(101, "ben", ["Asia Trading", "1 Raffles Place", "Singapore", "Singapore", "048616", ""], "9008584", NC,
         "Customer now in Singapore"),
    asia(102, "name", ["Asia Trading", "1266 Nanjing West Road", "China", "Shanghai", "200040", ""], "9008583", NC,
         "Customer now in Shanghai, China"),
    asia(103, "ben", ["Asia Trading", "Ajeltake Road", "Marshall Islands", "Majuro", "", ""], "9008582", NC,
         "Customer now in Majuro, Marshall Islands"),
    asia(104, "name", ["Asia Trading", "Zhonghang Road", "China", "Shenzhen", "", "Guangdong"], "9008582", NC,
         "Customer now in Shenzhen, Guangdong"),
    asia(105, "ben", ["Asia Trading", "100 King St W", "", "Toronto", "M5X 1A9", "Ontario"], "9008586", "CLEAR",
         "Toronto, Ontario (no country field)"),
    asia(106, "name", ["Asia Trading", "1201 3rd Ave", "", "Seattle", "98101", "Washington"], "9008585", "CLEAR",
         "Seattle, Washington (no country field)"),
    asia(107, "ben", ["Asia Trading", "200 Bay St", "Singapore", "Toronto", "M5J 2J2", "Ontario"], "9008584", NC,
         "Contradiction: Ontario with country Singapore"),
    asia(108, "name", ["Asia Trading", "8888 Odlin Cres", "China", "Richmond", "V6X 3Z8", "British Columbia"], "9008583", NC,
         "Contradiction: BC with country China"),
    asia(109, "ben", ["Asia Trading", "2750 Ingleton Ave", "", "", "", ""], "9008586", NC, "No location on our side"),
    asia(110, "ben", ["Asia Sun Trading Ltd", "4500 Kingsway", "", "Burnaby", "V5H 2A9", "British Columbia"], "9008586", NC,
         "Customer named like the listing"),
    asia(111, "name", ["Asia Trading Group Inc", "3500 No. 3 Road", "", "Richmond", "V6X 2B8", "British Columbia"], "9008584",
         "CLEAR", "Different, similar-named BC customer"),
    asia(112, "ben", ["Asia Trading", "1000 rue Sherbrooke O", "", "Montréal", "H3A 3G4", "Québec"], "9008585", "CLEAR",
         "Montréal, Québec (accents)"),
    asia(201, "name", ["Asia Trading", "6060 Minoru Blvd", "", "Richmond", "V6Y 2V8", "British Columbia"], "9008582", "CLEAR",
         "BC customer (Richmond) vs EAST ASIA TRADING"),
    asia(202, "ben", ["Asia Trading", "Pyay Road", "Myanmar", "Yangon", "", "Yangon Region"], "9008586", NC,
         "Customer in Yangon, Myanmar vs listing in Burma"),
    asia(203, "name", ["Asia Trading", "1 Raffles Quay", "Singapore", "Singapore", "048583", ""], "9008586", "CLEAR",
         "Customer in Singapore vs ASIA SUN TRADING (Burma)"),
    asia(204, "ben", ["Asia Trading", "1000 rue Sherbrooke O", "Burma", "Montreal", "H3A 3G4", "Quebec"], "9008586", NC,
         "Contradiction: Quebec with country Burma"),
    asia(205, "ben", ["East Asia Trading Import and Export Trade Co Ltd", "4500 Kingsway", "", "Burnaby", "V5H 2A9",
                      "British Columbia"], "9008582", NC, "Customer renamed to the full listed name"),
    asia(206, "name", ["Asia Trading", "Zhonghang Road", "", "Shenzhen", "", "Guangdong"], "9008582", NC,
         "Shenzhen, Guangdong (no country field)"),
    asia(207, "ben", ["Asia Trading", "4500 Kingsway", "", "Burnaby", "V5H 2A9", "BC"], "9008585", "CLEAR", "Province 'BC'"),
    asia(209, "ben", ["Asia Trading", "2750 Ingleton Ave", "Canada", "Burnaby", "V5C 5X4", "British Columbia"], "9008586",
         "CLEAR", "Country field Canada (score below 0.80)"),
    asia(210, "ben", ["Asia Trading", "88 Robson St", "", "Vancouver", "V6B 2A9", "B.C."], "9008584", "CLEAR", "Province 'B.C.'"),
]
_s = DB.execute("select search_fields, search_fields_value, entity_name, listing from alerts where case_id='9008586'").fetchone()
ASIA_ALERTS.append(A("A208", dict(id="MT-P208-REPEAT", search_fields=_s[0], search_fields_value=_s[1], xml_entity_name=_s[2],
                                  xml_listing=_s[3]), "CLEAR", "Exact repeat of whitelisted alert 9008586", "Asia Trading"))

# ---------------------------------------------------------------- real data ----------------
wb = openpyxl.load_workbook(WL, read_only=True)
it = wb["Whitelisted"].iter_rows(values_only=True)
hdr = [str(h or "") for h in next(it)]
W = [{h: r[i] for i, h in enumerate(hdr) if h} for r in it if r and r[0] is not None]
BY_ID = {str(w["ID"]): w for w in W}
MATCHES = [r for r in wb["Matches"].iter_rows(values_only=True)][1:]


def real(row, key, expected, title, source, fields=None, values=None, etype=None, suffix=""):
    labels = fields if isinstance(fields, list) else (fields or row["SEARCH_FIELDS"]).split(",")
    pairs = [(l, v) for l, v in zip(labels,
                                    values if values is not None else row["SEARCH_FIELDS_VALUE"].split(",")) if v]
    b = dict(id=f"RAW-{row['ID']}{suffix}", search_fields=",".join(l for l, _ in pairs),
             search_fields_value=",".join(v for _, v in pairs), xml_entity_name=v2(row["XML_LISTING"] or "")["name"],
             xml_listing=row["XML_LISTING"])
    if values is None:                                      # held-out alert exactly as recorded (blanks kept)
        b["search_fields"], b["search_fields_value"] = row["SEARCH_FIELDS"], row["SEARCH_FIELDS_VALUE"]
    if etype:
        b["xml_entity_type"] = etype
    return A(key, b, expected, title, source)


HELD = ["9013998", "9015349", "9017076", "9016985", "9013593", "9007866", "9011931", "9010983"]
REAL = [real(BY_ID[cid], f"R{i:02}", "CLEAR", f"Held-out real alert {cid}", "1000 Whitelisted (held out)")
        for i, cid in enumerate(HELD, 1)]
V = [("RV01", "9013998", ["Wei Tang", "1200-10000 100 Ave", "", "Surrey", "V3T 0A1", "British Columbia", "11/15/1978"], PERSON, "Individual", "DOB now the listed DOB"),
     ("RV02", "9016985", ["Samir Hamdan", "500 50th Ave E", "", "Vancouver", "V5X 0A1", "British Columbia", "12/15/1966"], PERSON, "Individual", "DOB now a listed DOB"),
     ("RV03", "9013593", ["Mahmoud Reza Kamali", "100 Campus Drive", "", "Burnaby", "V5A 0A1", "British Columbia", "03/15/1962"], PERSON, "Individual", "DOB now the listed DOB"),
     ("RV04", "9011931", ["Stephen Mark Pallister", "Church Street", "Guyana", "Georgetown", "", ""], None, None, "Customer now in Guyana"),
     ("RV05", "9010983", ["Mei-Lin Wong", "Xinyi Road", "Taiwan", "Taipei", "", "", "10/17/1975"], PERSON, None, "Customer now in Taiwan"),
     ("RV06", "9015349", ["Ian Carlow", "Suite 2 - 4600 Lakeview Blvd", "Canada", "Burnaby", "V5H 0A1", "British Columbia"], None, None, "Renamed to the listed person")]
for key, cid, vals, labels, et, title in V:
    REAL.append(real(BY_ID[cid], key, NC, f"Variant of {cid}: {title}", "1000 Whitelisted (variant)", labels, vals, et, f"-{key}"))
for i, cid in enumerate(["9013998", "9015349", "9016985", "9013593", "9010983"], 1):
    r = BY_ID[cid]
    pairs = [(l, v) for l, v in zip(r["SEARCH_FIELDS"].split(","), r["SEARCH_FIELDS_VALUE"].split(",")) if v and "Country" not in l]
    REAL.append(real(r, f"RN{i:02}", "CLEAR", f"Held-out {cid}, country field left out", "1000 Whitelisted (held out, no country)",
                     ",".join(l for l, _ in pairs), [v for _, v in pairs], suffix="-NOCTRY"))
P = [("RP01", "9013998", ["Wei Tang", "Nanjing West Road", "China", "Shanghai", "", ""], None, None, "CLEAR", "Now in Shanghai, no DOB"),
     ("RP02", "9016985", ["Samir Hamdan", "Via del Corso", "Italy", "Rome", "", ""], None, None, "CLEAR", "Now in Rome, no DOB"),
     ("RP03", "9007866", ["Yu Weng Wen", "8600 160A Street", "", "Surrey", "V4N 0A1", "British Columbia", "10/15/1982"], PERSON, "Individual", NC, "DOB now the listed DOB"),
     ("RP04", "9015349", ["Dr Ian Carlow Inc", "100 King St W", "", "Toronto", "M5X 1A9", "Ontario"], None, None, "CLEAR", "Holding company now in Toronto")]
for key, cid, vals, labels, et, exp, title in P:
    REAL.append(real(BY_ID[cid], key, exp, f"Variant of {cid}: {title}", "1000 Whitelisted (variant)", labels, vals, et, f"-{key}"))

# ---------------------------------------------------------------- Run 7 (W, M, T) -----------
run7 = [r for r in openpyxl.load_workbook(RUN7, read_only=True).active.iter_rows(values_only=True)][1:]
REC = {r[0]: r for r in run7}


def norm_tokens(name):
    return tuple(sorted(w for w in re.sub(r"[^a-z0-9 ]+", " ", (name or "").lower()).split()
                        if w not in {"co", "ltd", "inc", "limited", "corp", "the", "llc"}))


by_listed = collections.defaultdict(list)
for w in W:
    by_listed[norm_tokens(v2(str(w["XML_LISTING"] or ""))["name"])].append(w)
EXTRA = []
for key, rec in REC.items():
    values, listing_name = rec[2], re.sub(r" \([^()]*\)$", "", rec[3] or "")
    if key.startswith("W"):
        row = next(w for w in W if w["SEARCH_FIELDS_VALUE"] == values and
                   norm_tokens(v2(str(w["XML_LISTING"] or ""))["name"]) == norm_tokens(listing_name))
        EXTRA.append(real(row, key, "CLEAR", f"Held-out whitelisted alert {row['ID']}", "1000 Whitelisted (held out, random)"))
    elif key.startswith("M"):
        f, v, typ = next(m for m in MATCHES if m[1] == values)
        lrow = by_listed[norm_tokens(listing_name)][0]
        b = dict(id=f"P100-{key}", search_fields=f, search_fields_value=v,
                 xml_entity_name=v2(lrow["XML_LISTING"] or "")["name"], xml_listing=lrow["XML_LISTING"])
        if typ in ("Individual", "Corporate"):
            b["xml_entity_type"] = typ
        EXTRA.append(A(key, b, "unknown", f"Matches customer vs same-name listing (alert {lrow['ID']})", "Matches sheet"))
tp = [r for r in openpyxl.load_workbook(TP2, read_only=True)["Test Pack 2"].iter_rows(values_only=True)]
for t in (dict(zip(tp[0], r)) for r in tp[1:]):
    key = f"T{str(t['Case'])[-2:]}"
    if key in REC:
        exp = "unknown" if key in ("T46", "T47", "T48", "T49", "T50") else (
            NC if str(t["Expected"]).strip().upper() == "FLAG" else "CLEAR")
        b = dict(id=f"P100-{t['Case']}", search_fields=t["SEARCH_FIELDS"], search_fields_value=t["SEARCH_FIELDS_VALUE"],
                 xml_entity_name=t["XML_ENTITY_NAME"], xml_listing=t["XML_LISTING"])
        if t.get("XML_ENTITY_TYPE"):
            b["xml_entity_type"] = t["XML_ENTITY_TYPE"]
        EXTRA.append(A(key, b, exp, f"Test Pack 2 {t['Case']} ({t['Source']})", "Test Pack 2"))

PACK = ASIA_ALERTS + REAL + EXTRA
order = [r[0] for r in run7]
PACK.sort(key=lambda a: order.index(a["key"]) if a["key"] in order else 999)
# ---- check against the recorded payloads ------------------------------------------------------
bad = [a["key"] for a in PACK if a["key"] in REC and REC[a["key"]][2] != a["body"]["search_fields_value"]]
missing = [k for k in order if k not in {a["key"] for a in PACK}]
json.dump(PACK, open(os.path.join(HERE, "pack101.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(f"pack101.json: {len(PACK)} alerts | differ from Run 7 record: {bad or 'none'} | missing: {missing or 'none'}")
print(collections.Counter(a["expected"] for a in PACK))
