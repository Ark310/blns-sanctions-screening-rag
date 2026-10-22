# -*- coding: utf-8 -*-
"""Load whitelist records from an Excel file into the API: each sheet's rows become JSON
records in the WL_Records format and are sent to POST /whitelist/add in batches.

  python excel_to_whitelist.py <file.xlsx> [--api http://127.0.0.1:8000] [--batch 5000]
                               [--json-out records.json] [--dry-run]

Every sheet with a ClientID column is read. Rows missing a required field are not sent; they
are listed at the end. A ClientID + Unique_ID pair sent again replaces the stored record (the
API's rule), so loading a file twice is harmless. X-API-Key is read from BLNS_API_KEY if set.
"""
import argparse
import json
import os
import sys
import time

import httpx
from openpyxl import load_workbook

COLUMNS = ["ClientID", "Unique_ID", "Screened_Fields", "Screened_Values", "Database_Screened",
           "Screened_Date", "Matched_Details", "Analyst_Allow_Reasoning"]
REQUIRED = COLUMNS[:-1]


def _text(v):
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    return s or None


def read_records(path):
    """(records, problems): records as dicts of COLUMNS; problems as (sheet, row, missing fields)."""
    records, problems = [], []
    wb = load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else None for h in next(it, ())]
        if "ClientID" not in header:
            continue
        pos = {c: header.index(c) for c in COLUMNS if c in header}
        for n, row in enumerate(it, start=2):
            if not row or all(v in (None, "") for v in row):
                continue
            rec = {c: _text(row[pos[c]]) if c in pos and pos[c] < len(row) else None for c in COLUMNS}
            missing = [c for c in REQUIRED if not rec[c]]
            if missing:
                problems.append((ws.title, n, missing))
            else:
                records.append(rec)
    return records, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--batch", type=int, default=5000)
    ap.add_argument("--json-out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    started = time.time()
    records, problems = read_records(a.xlsx)
    print(f"read {len(records)} complete records in {time.time() - started:.0f}s; "
          f"{len(problems)} rows skipped for missing fields")
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        print(f"JSON written: {a.json_out}")
    if a.dry_run:
        return
    headers = {"X-API-Key": os.environ["BLNS_API_KEY"]} if os.environ.get("BLNS_API_KEY") else {}
    added = replaced = 0
    for start in range(0, len(records), a.batch):
        part = records[start:start + a.batch]
        r = httpx.post(f"{a.api.rstrip('/')}/whitelist/add", json=part, headers=headers, timeout=600)
        if r.status_code != 200:
            sys.exit(f"batch at record {start} failed: HTTP {r.status_code} {r.text[:500]}")
        body = r.json()
        added, replaced = added + body["added"], replaced + body["replaced"]
        print(f"  sent {start + len(part)}/{len(records)} - added {body['added']}, replaced {body['replaced']}")
    print(f"done in {time.time() - started:.0f}s: added {added}, replaced {replaced}")
    if problems:
        print("rows not sent (sheet, Excel row, missing fields):")
        for p in problems:
            print("  ", p)


if __name__ == "__main__":
    main()
