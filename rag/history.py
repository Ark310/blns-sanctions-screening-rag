"""SQLite adjudication history for /adjudicate/fastv2, /fastv3 and /fastv4.

Jobs the vector store cannot do well:

1. SAME-ENTITY LOOKUP over EVERY past case. The Chroma path only sees the top-k
   nearest documents, so a prior confirmed hit ranked sixth was invisible to the
   "never auto-clear a confirmed entity" gate. Here each past screened name is
   indexed by its tokens and their Soundex codes; candidates sharing any key are
   re-ranked with the engine's own OFAC-style name score, and a past case is the
   same entity when that score is >= HISTORY_SAME_ENTITY (0.95). ~1 ms.

2. EMBEDDING CACHE. The query embedding (~135 ms on bge-m3) is stored under a hash
   of (model, text), so a party screened again reuses it.

3. EXACT-REPEAT LOOKUP (fastv3). Each past alert's whole payload -- search field
   labels and values, the listing's entity/best/full names and the full listing
   text including notes -- is stored as a fingerprint (spacing and case ignored;
   vendor scores and the alert id left out). An identical new alert finds every
   earlier decision on it in one indexed read.

4. SAME-LISTING LOOKUP and PAST PAYLOADS (fastv4). Each past alert's full payload
   is kept, with a fingerprint of its LexisNexis side alone (entity/best/full names
   and the full listing text; spacing and case ignored), so every past alert
   against the identical listing is found whoever the customer was, and a past
   alert can be re-read field by field ("then" vs "now").

Chroma stays the source of "cases like this one" precedents for the LLM; this
file never replaces it. Build once from Chroma with:
    python -m rag.history --build
after which ingest writes every new case to both stores.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import threading

from app.comparison import canonical_tokens, ofac_name_similarity, screened_party_of, soundex
from models.schemas import CaseRecord, RetrievedCase

# OFAC name score at or above which a past case is the SAME entity. Deliberately
# stricter than the 0.80 alert gate: measured on the 211 distinct past names, 0.80
# linked 80 of them to someone else (David Bryce -> David John Blake), 0.90-0.95
# still paired different people (Jamie Morton ~ Helen June Marr), and every link
# at >= 0.95 was the same entity written differently (spacing, punctuation, a
# middle name or initial).
HISTORY_SAME_ENTITY = 0.95

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id             TEXT PRIMARY KEY,
    screened_party TEXT NOT NULL,
    screened_name  TEXT NOT NULL,
    verdict        TEXT NOT NULL,
    document       TEXT NOT NULL,
    metadata       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS name_keys (
    key     TEXT NOT NULL,
    case_id TEXT NOT NULL,
    PRIMARY KEY (key, case_id)
);
CREATE INDEX IF NOT EXISTS name_keys_key ON name_keys (key);
CREATE TABLE IF NOT EXISTS payloads (
    case_id     TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS payloads_fp ON payloads (fingerprint);
CREATE TABLE IF NOT EXISTS alerts (
    case_id             TEXT PRIMARY KEY,
    listing_fp          TEXT NOT NULL,
    search_fields       TEXT,
    search_fields_value TEXT,
    entity_name         TEXT,
    best_name           TEXT,
    full_name           TEXT,
    listing             TEXT,
    file_date           TEXT
);
CREATE INDEX IF NOT EXISTS alerts_listing_fp ON alerts (listing_fp);
CREATE TABLE IF NOT EXISTS embed_cache (
    text_hash TEXT PRIMARY KEY,
    vector    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS note_reasons (
    case_id TEXT PRIMARY KEY,
    remarks TEXT NOT NULL,
    reasons TEXT NOT NULL
);
"""


def payload_fingerprint(search_fields, search_fields_value, entity_name, best_name,
                        full_name, listing) -> str:
    """Hash of an alert's whole payload: spacing and case ignored, every other
    character significant. Vendor scores and the alert id are not part of it."""
    parts = [re.sub(r"\s+", " ", str(v or "")).strip().lower()
             for v in (search_fields, search_fields_value, entity_name, best_name, full_name, listing)]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def listing_fingerprint(entity_name, best_name, full_name, listing) -> str:
    """Hash of the LexisNexis side of an alert only: two alerts share it when they
    were raised against the identical listing, whoever the customer was."""
    parts = [re.sub(r"\s+", " ", str(v or "")).strip().lower()
             for v in (entity_name, best_name, full_name, listing)]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def listing_fingerprint_of_case(case) -> str:
    return listing_fingerprint(case.xml_entity_name, case.xml_best_name, case.xml_full_name,
                               case.xml_listing)


def alert_of_row(row: dict) -> dict:
    """The stored payload of one source row (see HistoryStore.alert_payload)."""
    return dict(search_fields=row.get("SEARCH_FIELDS"), search_fields_value=row.get("SEARCH_FIELDS_VALUE"),
                entity_name=row.get("XML_ENTITY_NAME"), best_name=row.get("XML_BEST_NAME"),
                full_name=row.get("XML_FULL_NAME"), listing=row.get("XML_LISTING"),
                file_date=str(row.get("XML_FILE_DATE") or "") or None)


def fingerprint_of_case(case) -> str:
    return payload_fingerprint(case.search_fields, case.search_fields_value, case.xml_entity_name,
                               case.xml_best_name, case.xml_full_name, case.xml_listing)


def fingerprint_of_row(row: dict) -> str:
    return payload_fingerprint(row.get("SEARCH_FIELDS"), row.get("SEARCH_FIELDS_VALUE"),
                               row.get("XML_ENTITY_NAME"), row.get("XML_BEST_NAME"),
                               row.get("XML_FULL_NAME"), row.get("XML_LISTING"))


def name_keys(name: str) -> set[str]:
    """Index keys for a name: each token, and each token's Soundex code."""
    keys = set()
    for token in canonical_tokens(name):
        keys.add("t:" + token)
        code = soundex(token)
        if code:
            keys.add("s:" + code)
    return keys


def listed_name_keys(names) -> set[str]:
    """Index keys for the LISTED (LexisNexis) names of an alert, kept apart from the
    screened-name keys by an "L" prefix."""
    return {"L" + k for n in names if n for k in name_keys(n)}


def name_from_search_fields(fields: str | None, values: str | None) -> str:
    """The screened party's name from the labelled search fields.

    First Name + Last Name layouts are joined ("MICHAEL", "GRAVES" -> "MICHAEL
    GRAVES"); otherwise the first field labelled "... Name". "" when the labels
    and values cannot be aligned.
    """
    labels = [f.strip().lower() for f in (fields or "").split(",")]
    vals = [v.strip() for v in (values or "").split(",")]
    if not labels or len(labels) != len(vals):
        return ""
    by = dict(zip(labels, vals))
    first, last = by.get("first name", ""), by.get("last name", "")
    if first or last:
        return " ".join(v for v in (first, last) if v)
    return next((v for lab, v in zip(labels, vals) if lab.endswith("name") and v), "")


def _screened_name(document: str) -> str:
    """Fallback when no labelled fields are known: the first segment of a stored
    'Screened party: NAME, street, ...' string. Wrong for First/Last layouts
    ('MICHAEL, GRAVES, ...' -> 'MICHAEL'), so labelled names are preferred."""
    return screened_party_of(document).split(",")[0].strip()


class HistoryStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._db.commit()

    # ---- write --------------------------------------------------------------
    def upsert(self, records: list[CaseRecord], names: dict[str, str] | None = None,
               fingerprints: dict[str, str] | None = None, alerts: dict[str, dict] | None = None) -> int:
        """Add or replace past cases. `names` maps case id -> screened name from the
        labelled search fields (see name_from_search_fields); a case missing from
        it falls back to the first segment of its document. `fingerprints` maps
        case id -> payload fingerprint (see payload_fingerprint). Records without a
        screened party are skipped."""
        n = 0
        names = names or {}
        fingerprints = fingerprints or {}
        alerts = alerts or {}
        with self._lock:
            for r in records:
                party = screened_party_of(r.document)
                name = names.get(r.id) or _screened_name(r.document)
                if not name:
                    continue
                meta = r.metadata or {}
                self._db.execute("DELETE FROM name_keys WHERE case_id = ?", (r.id,))
                self._db.execute(
                    "INSERT OR REPLACE INTO cases VALUES (?, ?, ?, ?, ?, ?)",
                    (r.id, party, name, meta.get("verdict", ""), r.document,
                     json.dumps(meta, ensure_ascii=False)))
                self._db.executemany("INSERT OR IGNORE INTO name_keys VALUES (?, ?)",
                                     [(k, r.id) for k in name_keys(name)])
                a = alerts.get(r.id) or {}
                listed = [meta.get("listed_name"), a.get("entity_name"), a.get("best_name"), a.get("full_name")]
                self._db.executemany("INSERT OR IGNORE INTO name_keys VALUES (?, ?)",
                                     [(k, r.id) for k in listed_name_keys(listed)])
                if fingerprints.get(r.id):
                    self._db.execute("INSERT OR REPLACE INTO payloads VALUES (?, ?)",
                                     (r.id, fingerprints[r.id]))
                a = alerts.get(r.id)
                if a:
                    self._db.execute(
                        "INSERT OR REPLACE INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (r.id, listing_fingerprint(a.get("entity_name"), a.get("best_name"),
                                                   a.get("full_name"), a.get("listing")),
                         a.get("search_fields"), a.get("search_fields_value"), a.get("entity_name"),
                         a.get("best_name"), a.get("full_name"), a.get("listing"), a.get("file_date")))
                n += 1
            self._db.commit()
        return n

    # ---- read ---------------------------------------------------------------
    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM cases").fetchone()[0]

    def same_entity(self, screened_name: str,
                    threshold: float = HISTORY_SAME_ENTITY) -> list[RetrievedCase]:
        """Every past case whose screened party is this entity: OFAC name score
        (anchored on the current screened name) >= threshold. Best first.
        `distance` is 1 - name score, so the field keeps its 'lower is closer' sense."""
        keys = name_keys(screened_name or "")
        if not keys:
            return []
        marks = ",".join("?" * len(keys))
        with self._lock:
            rows = self._db.execute(
                f"SELECT DISTINCT c.id, c.screened_name, c.document, c.metadata FROM cases c "
                f"JOIN name_keys k ON k.case_id = c.id WHERE k.key IN ({marks})",
                sorted(keys)).fetchall()
        hits = []
        for case_id, past_name, document, metadata in rows:
            score = ofac_name_similarity(screened_name, past_name)
            if score >= threshold:
                hits.append((score, RetrievedCase(id=case_id, document=document,
                                                  metadata=json.loads(metadata),
                                                  distance=round(1.0 - score, 4))))
        hits.sort(key=lambda h: (-h[0], h[1].id))
        return [h[1] for h in hits]

    def similar_listed(self, listed_names, threshold: float) -> list[tuple[float, RetrievedCase]]:
        """Past alerts whose LISTED name is similar to any of these listed names:
        (best OFAC score over the name variants, case), best first."""
        keys = listed_name_keys(listed_names)
        if not keys:
            return []
        marks = ",".join("?" * len(keys))
        with self._lock:
            rows = self._db.execute(
                f"SELECT DISTINCT c.id, c.document, c.metadata, a.entity_name, a.best_name, a.full_name "
                f"FROM cases c JOIN name_keys k ON k.case_id = c.id LEFT JOIN alerts a ON a.case_id = c.id "
                f"WHERE k.key IN ({marks})", sorted(keys)).fetchall()
        hits = []
        for case_id, document, metadata, en, bn, fn in rows:
            meta = json.loads(metadata)
            past = [n for n in (meta.get("listed_name"), en, bn, fn) if n]
            score = max((ofac_name_similarity(a, b) for a in listed_names if a for b in past), default=0.0)
            if score >= threshold:
                hits.append((score, RetrievedCase(id=case_id, document=document, metadata=meta,
                                                  distance=round(1.0 - score, 4))))
        hits.sort(key=lambda h: (-h[0], h[1].id))
        return hits

    def repeats(self, fingerprint: str) -> list[RetrievedCase]:
        """Every past alert with this exact payload fingerprint (distance 0.0)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT c.id, c.document, c.metadata FROM payloads p JOIN cases c ON c.id = p.case_id "
                "WHERE p.fingerprint = ? ORDER BY c.id", (fingerprint,)).fetchall()
        return [RetrievedCase(id=i, document=d, metadata=json.loads(m), distance=0.0) for i, d, m in rows]

    def same_listing(self, listing_fp: str) -> list[RetrievedCase]:
        """Every past alert raised against the identical LexisNexis listing."""
        with self._lock:
            rows = self._db.execute(
                "SELECT c.id, c.document, c.metadata FROM alerts a JOIN cases c ON c.id = a.case_id "
                "WHERE a.listing_fp = ? ORDER BY c.id", (listing_fp,)).fetchall()
        return [RetrievedCase(id=i, document=d, metadata=json.loads(m), distance=0.0) for i, d, m in rows]

    def alert_payload(self, case_id: str) -> dict | None:
        """The stored payload of a past alert, or None if it was not recorded."""
        with self._lock:
            row = self._db.execute(
                "SELECT search_fields, search_fields_value, entity_name, best_name, full_name, "
                "listing, file_date FROM alerts WHERE case_id = ?", (case_id,)).fetchone()
        if not row:
            return None
        keys = ("search_fields", "search_fields_value", "entity_name", "best_name", "full_name",
                "listing", "file_date")
        return dict(zip(keys, row))

    # ---- analyst-note reasons (read once by the AI, see app/note_reasons.py) ----
    def set_note_reasons(self, case_id: str, remarks: str, reasons: list[dict]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO note_reasons VALUES (?, ?, ?)",
                             (case_id, remarks or "", json.dumps(reasons, ensure_ascii=False)))
            self._db.commit()

    def note_reasons(self, case_id: str, remarks: str | None = None) -> list[dict] | None:
        """The reasons the AI read from this case's note; None when the note was never
        read, or was read before it changed (when `remarks` is given)."""
        with self._lock:
            row = self._db.execute("SELECT remarks, reasons FROM note_reasons WHERE case_id = ?",
                                   (case_id,)).fetchone()
        if not row or (remarks is not None and row[0] != (remarks or "")):
            return None
        return json.loads(row[1])

    def cases_without_note_reasons(self, every: bool = False) -> list[tuple[str, str]]:
        """(case id, remarks) of every case whose current note has not been read
        (every=True: of every case)."""
        with self._lock:
            rows = self._db.execute("SELECT id, metadata FROM cases").fetchall()
            done = dict(self._db.execute("SELECT case_id, remarks FROM note_reasons").fetchall())
        out = []
        for cid, meta in rows:
            remarks = (json.loads(meta) or {}).get("remarks", "") or ""
            if every or done.get(cid) != remarks:
                out.append((cid, remarks))
        return out

    # ---- embedding cache ----------------------------------------------------
    def cached_embedding(self, text: str, embedder) -> list[float]:
        key = hashlib.sha256(f"{embedder.model}\n{text}".encode("utf-8")).hexdigest()
        with self._lock:
            row = self._db.execute("SELECT vector FROM embed_cache WHERE text_hash = ?",
                                   (key,)).fetchone()
        if row:
            return json.loads(row[0])
        vector = embedder.embed([text])[0]
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO embed_cache VALUES (?, ?)",
                             (key, json.dumps(vector)))
            self._db.commit()
        return vector


def labels_from_xlsx(paths: list[str]) -> tuple[dict[str, str], dict[str, str], dict[str, dict]]:
    """(case id -> screened name, case id -> payload fingerprint, case id -> payload)
    from the source exports: names from the SEARCH_FIELDS labels, fingerprints and
    payloads from the whole row."""
    from ingest.ingest import _parse_id, load_rows
    names: dict[str, str] = {}
    prints: dict[str, str] = {}
    alerts: dict[str, dict] = {}
    for path in paths:
        for row in load_rows(path):
            case_id = _parse_id(row.get("ID"))
            if not case_id:
                continue
            name = name_from_search_fields(row.get("SEARCH_FIELDS"), row.get("SEARCH_FIELDS_VALUE"))
            if name:
                names[case_id] = name
            prints[case_id] = fingerprint_of_row(row)
            alerts[case_id] = alert_of_row(row)
    return names, prints, alerts


def build_from_chroma(history: HistoryStore, store, names: dict[str, str] | None = None,
                      fingerprints: dict[str, str] | None = None,
                      alerts: dict[str, dict] | None = None) -> int:
    """Copy every case in the Chroma collection into the history (idempotent)."""
    got = store.collection.get(include=["documents", "metadatas"])
    records = [CaseRecord(id=i, document=d or "", metadata=m or {})
               for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
    return history.upsert(records, names=names, fingerprints=fingerprints, alerts=alerts)


def main():
    from app.config import get_settings
    from rag.store import CorpusStore

    parser = argparse.ArgumentParser(description="SQLite adjudication history")
    parser.add_argument("--build", action="store_true", help="copy every Chroma case into SQLite")
    parser.add_argument("--source", default="data_inbox",
                        help="source xlsx file or folder, for the labelled screened names")
    args = parser.parse_args()
    settings = get_settings()
    history = HistoryStore(settings.history_db)
    if args.build:
        from ingest.ingest import _resolve_paths
        store = CorpusStore(settings.chroma_dir, settings.collection_name, embedder=None)
        names, prints, alerts = labels_from_xlsx(_resolve_paths(args.source))
        n = build_from_chroma(history, store, names=names, fingerprints=prints, alerts=alerts)
        print(f"[history] copied {n} of {store.stats()['count']} Chroma cases; "
              f"{len(names)} named from labelled search fields, {len(prints)} payload fingerprints, "
              f"{len(alerts)} payloads")
    print(f"[history] {settings.history_db}: {history.count()} cases")


if __name__ == "__main__":
    main()
