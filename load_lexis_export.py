# -*- coding: utf-8 -*-
"""Load a LexisNexis alert export (one alert per row: SEARCH_FIELDS, SEARCH_FIELDS_VALUE,
XML_LISTING, REMARKS ...) into whitelist.db, and cache its embeddings.

  python load_lexis_export.py <file.xlsx> [sheet] [client_id]

Column mapping (every row screens exactly one party):
  ClientID        the client_id argument (default: groq-test)
  Source_ID       ID (the alert's own number, unique)
  Entity_Name     the party's name field, or First Name + Initial + Last Name
  Entity_Type     Individual for First/Last Name layouts, Organization for bank layouts, else blank
  Entity_Country / State / City   the party's Country / Province / City field
  Matched_Payload XML_LISTING
  Analyst_Remarks REMARKS
Alias, street, post code and instruction fields have no whitelist column and are not stored.
"""
import sys
import time
from pathlib import Path

from openpyxl import load_workbook

from app import gateway2, wl_db
from app.gateway2 import Gateway2Config

DEFAULT_CLIENT = "groq-test"


def read_sheet(path, sheet):
    wb = load_workbook(path, read_only=True, data_only=True)
    it = wb[sheet].iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else None for h in next(it)]
    out = []
    for r in it:
        if r and any(v not in (None, "") for v in r):
            out.append({h: v for h, v in zip(header, r) if h})
    return out


def _text(v):
    s = "" if v is None else str(v).strip()
    return s or None


def to_entry(row: dict, client_id: str) -> dict:
    """One export row in the whitelist's column layout."""
    fields = [f.strip() for f in str(row.get("SEARCH_FIELDS") or "").split(",") if f.strip()]
    values = str(row.get("SEARCH_FIELDS_VALUE") or "").split(",")
    values += [""] * (len(fields) - len(values))                  # a row may end short
    first = middle = last = full = country = state = city = None
    for f, v in zip(fields, values):
        key, v = f.lower(), _text(v)
        if key == "first name":
            first = v
        elif key == "initial":
            middle = v
        elif key == "last name":
            last = v
        elif key == "alias":
            continue
        elif key.rstrip(":").endswith("name"):
            full = full or v
        elif "country" in key:
            country = country or v
        elif "province" in key:
            state = state or v
        elif "city" in key:
            city = city or v
    name = full or " ".join(x for x in (first, middle, last) if x) or None
    lowered = [f.lower() for f in fields]
    etype = ("Individual" if "first name" in lowered
             else "Organization" if any("bank name" in f or "interbank" in f for f in lowered) else None)
    return dict(ClientID=client_id, Source_ID=_text(row.get("ID")), Entity_Name=name, Entity_Type=etype,
                Entity_DOB=None, Entity_Country=country, Entity_Identification=None, State=state, City=city,
                Matched_Payload=_text(row.get("XML_LISTING")), Analyst_Remarks=_text(row.get("REMARKS")))


def load(path, sheet="PreviouslyWhitelisted", client_id=DEFAULT_CLIENT):
    rows = read_sheet(path, sheet)
    entries = [to_entry(r, client_id) for r in rows]
    skipped = [e["Source_ID"] for e in entries if not e["Entity_Name"] or not e["Matched_Payload"]]
    entries = [e for e in entries if e["Entity_Name"] and e["Matched_Payload"]]
    con = wl_db.connect()
    try:
        have = con.execute(f"SELECT COUNT(*) FROM WL_Database_Raw WHERE {wl_db.SAME_CLIENT}",
                           (wl_db.client_key(client_id),)).fetchone()[0]
        if have:
            raise SystemExit(f"{have} rows for client {client_id!r} are already loaded; nothing done.")
        started, norm = time.time(), 0
        with con:
            for e in entries:
                norm += wl_db.insert_entry(con, e)[1]
        print(f"loaded {len(entries)} rows ({norm} normalized rows) for client {client_id!r} in "
              f"{time.time() - started:.0f}s; skipped {len(skipped)} without a name or listing: {skipped}")
        cfg = Gateway2Config(embed_on_cpu=False, embed_timeout_s=300)   # bulk: the GPU is free
        started = time.time()

        def progress(done, total):
            if done == total or done % 2048 == 0:
                print(f"  embedded {done}/{total} distinct chunks ({time.time() - started:.0f}s)")
        n = gateway2.embed_missing(con, gateway2.ollama_embedder(cfg), cfg, client_id, batch=64, progress=progress)
        print(f"embedding cache ready: {n} new distinct chunks in {time.time() - started:.0f}s")
    finally:
        con.close()


if __name__ == "__main__":
    load(sys.argv[1], *(sys.argv[2:4]))
