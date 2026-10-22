# -*- coding: utf-8 -*-
"""Whitelist database (storage/whitelist.db): table WL_Records, one row per whitelisted alert,
in the client's own format.

  ClientID, Unique_ID          the record's identity (together); clients never mix
  Screened_Fields, Screened_Values   our customer, as comma-separated field names / values
  Database_Screened, Screened_Date   stored, not used in matching
  Matched_Details              the LexisNexis listing text that was hit
  Analyst_Allow_Reasoning      why the analyst whitelisted it (read by the AI review)

Sending a ClientID + Unique_ID pair again replaces the stored record. The matching code works
on an "alert" dict (to_alert): our customer's fields parsed from Screened_Fields/Values
(app/screened.py), plus the listing and the reasoning. WL_ID is the row's internal rowid, used
only by the embedding cache (app/gateway2.py).
"""
import re
import sqlite3
from pathlib import Path

from app.screened import parse_screened

DB_PATH = Path(__file__).resolve().parent.parent / "storage" / "whitelist.db"

COLUMNS = ["ClientID", "Unique_ID", "Screened_Fields", "Screened_Values", "Database_Screened",
           "Screened_Date", "Matched_Details", "Analyst_Allow_Reasoning"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS WL_Records (
    ClientID                 TEXT NOT NULL,
    Unique_ID                TEXT NOT NULL,
    Screened_Fields          TEXT NOT NULL,
    Screened_Values          TEXT NOT NULL,
    Database_Screened        TEXT,
    Screened_Date            TEXT,
    Matched_Details          TEXT NOT NULL,
    Analyst_Allow_Reasoning  TEXT,
    PRIMARY KEY (ClientID, Unique_ID)
);
CREATE INDEX IF NOT EXISTS WL_Records_client ON WL_Records (ClientID);
"""

# Tables of the earlier layout; dropped when they are empty.
_LEGACY = ("WL_Matched_Payload_Normalized", "WL_Database_Raw")

# Whitelisted records are only ever compared within one client: ClientID equal, ignoring case
# and surrounding spaces. ClientIDs are stored trimmed.
SAME_CLIENT = "lower(trim(ClientID)) = ?"


def client_key(client_id) -> str:
    return str(client_id or "").strip().lower()


def connect(path=None):
    con = sqlite3.connect(path or DB_PATH, timeout=30)      # background embedding may hold a write
    con.row_factory = sqlite3.Row
    for t in _LEGACY:
        if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone() \
                and not con.execute(f'SELECT 1 FROM "{t}" LIMIT 1').fetchone():
            con.execute(f'DROP TABLE "{t}"')
    con.executescript(SCHEMA)
    return con


def _clean(v):
    s = "" if v is None else str(v).strip()
    return s or None


def upsert(con, record: dict) -> str:
    """Store one record (keys COLUMNS). Returns "added" or "replaced". A replaced record whose
    Matched_Details changed loses its cached embeddings, so they are rebuilt."""
    rec = {c: _clean(record.get(c)) for c in COLUMNS}
    old = con.execute("SELECT rowid, Matched_Details FROM WL_Records WHERE ClientID = ? AND Unique_ID = ?",
                      (rec["ClientID"], rec["Unique_ID"])).fetchone()
    if old is None:
        con.execute(f"INSERT INTO WL_Records ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                    [rec[c] for c in COLUMNS])
        return "added"
    con.execute(f"UPDATE WL_Records SET {', '.join(f'{c} = ?' for c in COLUMNS[2:])} WHERE rowid = ?",
                [rec[c] for c in COLUMNS[2:]] + [old["rowid"]])
    if old["Matched_Details"] != rec["Matched_Details"] and _has_cache(con):
        con.execute("DELETE FROM WL_Payload_Chunks WHERE WL_ID = ?", (old["rowid"],))
    return "replaced"


def _has_cache(con) -> bool:
    return bool(con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='WL_Payload_Chunks'").fetchone())


def get_record(con, client_id, unique_id):
    row = con.execute(f"SELECT * FROM WL_Records WHERE {SAME_CLIENT} AND Unique_ID = ?",
                      (client_key(client_id), str(unique_id).strip())).fetchone()
    return dict(row) if row else None


def to_alert(row: dict) -> dict:
    """A record (or a match request) as the matching code reads it: our customer parsed from
    Screened_Fields / Screened_Values, the listing, and the analyst's reasoning."""
    c = parse_screened(row.get("Screened_Fields"), row.get("Screened_Values"))
    return dict(WL_ID=row.get("WL_ID"), ClientID=_clean(row.get("ClientID")), Source_ID=_clean(row.get("Unique_ID")),
                Entity_Name=c["name"], Entity_Type=c["entity_type"], Entity_DOB=c["dob"],
                Entity_Country=c["country"], Entity_Identification=c["identification"], State=c["state"],
                City=c["city"], Matched_Payload=row.get("Matched_Details") or "",
                Analyst_Remarks=_clean(row.get("Analyst_Allow_Reasoning")),
                Screened_Fields=row.get("Screened_Fields") or "", Screened_Values=row.get("Screened_Values") or "")


def alerts_where(con, where: str, args) -> list[dict]:
    """to_alert of every WL_Records row matching a WHERE clause, with WL_ID = rowid."""
    return [to_alert(dict(r)) for r in con.execute(f"SELECT rowid AS WL_ID, * FROM WL_Records WHERE {where}", args)]


_NO_DETAILS = re.compile(r"^\W*entity\s+details\s+not\s+available\W*$", re.I)


def no_listing_details(matched_details) -> bool:
    """LexisNexis gave no details of what was matched (e.g. 'Entity Details NOT AVAILABLE')."""
    text = re.sub(r"\s+", " ", str(matched_details or "")).strip()
    return not text or bool(_NO_DETAILS.match(text))


if __name__ == "__main__":
    connect().close()
    print(f"ready: {DB_PATH}")
