import argparse
import glob
import os

import openpyxl

from app.config import get_settings
from app.llm import LLMClient
from ingest.parse import (
    normalize_text,
    parse_search_fields,
    parse_listing,
    build_case_text,
)
from ingest.verdict import extract_verdict
from models.schemas import CaseRecord, UpsertSummary
from rag.embeddings import Embedder
from rag.history import HistoryStore
from rag.store import CorpusStore

HEADERS = [
    "ID", "BLNS_BATCH_ID", "BLNS_TRANS_ID", "SEARCH_FIELDS", "SEARCH_FIELDS_VALUE",
    "XML_ENTITY_NAME", "XML_ENTITY_SCORE", "XML_BEST_NAME", "XML_FULL_NAME",
    "XML_SCORE", "XML_FILE_NAME", "XML_FILE_DATE", "XML_LISTING", "REMARKS",
]


def load_rows(path: str) -> list[dict]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb["Sheet1"] if "Sheet1" in wb.sheetnames else wb.worksheets[0]
    rows_iter = ws.iter_rows(values_only=True)
    header = next(rows_iter)
    header = [h for h in header if h is not None]
    out: list[dict] = []
    for values in rows_iter:
        cells = list(values)[: len(header)]
        if all(c is None or str(c).strip() == "" for c in cells):
            continue
        out.append({header[i]: cells[i] if i < len(cells) else None for i in range(len(header))})
    wb.close()
    return out


def _parse_id(value) -> str | None:
    """Normalize an xlsx 'ID' cell to a canonical string id.

    Handles openpyxl float-typed ids (e.g. 5100101.0) and rejects
    non-numeric spillover-fragment text (continuation rows of a wrapped
    multi-line cell) by returning None.
    """
    if value is None:
        return None
    try:
        f = float(str(value).strip())
    except ValueError:
        return None
    if f != int(f):
        return None
    return str(int(f))


def row_to_record(row: dict, llm=None) -> CaseRecord:
    search = parse_search_fields(row.get("SEARCH_FIELDS"), row.get("SEARCH_FIELDS_VALUE"))
    matched = [
        normalize_text(row.get("XML_ENTITY_NAME")),
        normalize_text(row.get("XML_BEST_NAME")),
        normalize_text(row.get("XML_FULL_NAME")),
    ]
    listing = parse_listing(row.get("XML_LISTING"))
    remarks = normalize_text(row.get("REMARKS"))
    verdict = extract_verdict(remarks, llm=llm)
    document = build_case_text(search, matched, listing)

    metadata = {
        "verdict": verdict.label,
        "tags": ", ".join(verdict.tags),
        "listed_name": listing.get("listed_name") or "",
        "countries": ", ".join(listing.get("countries") or []),
        "reference_no": listing.get("reference_no") or "",
        "remarks": remarks,
    }
    return CaseRecord(id=_parse_id(row.get("ID")), document=document, metadata=metadata)


def ingest_file(path: str, store, llm=None, history=None) -> UpsertSummary:
    rows = load_rows(path)
    records = []
    for r in rows:
        if _parse_id(r.get("ID")) is None:
            continue
        record = row_to_record(r, llm=llm)
        if not record.document.strip():
            # Defensive guard: a blank document would produce a degenerate
            # embedding, so skip it rather than upsert it.
            continue
        records.append(record)
    skipped = len(rows) - len(records)
    store_summary = store.upsert(records)
    if history is not None:           # SQLite history for /adjudicate/fastv2
        from rag.history import alert_of_row, fingerprint_of_row, name_from_search_fields
        names, prints, alerts = {}, {}, {}
        for r in rows:
            case_id = _parse_id(r.get("ID"))
            if case_id:
                names[case_id] = name_from_search_fields(r.get("SEARCH_FIELDS"),
                                                         r.get("SEARCH_FIELDS_VALUE"))
                prints[case_id] = fingerprint_of_row(r)
                alerts[case_id] = alert_of_row(r)
        history.upsert(records, names=names, fingerprints=prints, alerts=alerts)
    summary = UpsertSummary(upserted=store_summary.upserted, skipped=skipped)
    print(
        f"[ingest] {os.path.basename(path)}: {summary.upserted} upserted, "
        f"{summary.skipped} skipped"
    )
    return summary


def _resolve_paths(path: str) -> list[str]:
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.xlsx")))
    return [path]


def main():
    parser = argparse.ArgumentParser(description="Ingest LexisNexis xlsx into the corpus.")
    parser.add_argument("--path", default="data_inbox", help="xlsx file or directory")
    parser.add_argument("--use-llm", action="store_true", help="use LLM for verdict labeling")
    args = parser.parse_args()

    settings = get_settings()
    embedder = Embedder(settings.ollama_base_url, settings.embed_model)
    store = CorpusStore(settings.chroma_dir, settings.collection_name, embedder)
    history = HistoryStore(settings.history_db)
    llm = None
    if args.use_llm:
        llm = LLMClient(
            settings.ollama_base_url, settings.llm_model,
            temperature=settings.llm_temperature, max_retries=settings.llm_max_retries,
        )

    files = _resolve_paths(args.path)
    if not files:
        print(f"[ingest] no .xlsx files found at {args.path}")
        return
    total = 0
    for f in files:
        total += ingest_file(f, store, llm=llm, history=history).upserted
    print(f"[ingest] done. total upserted: {total}. corpus size: {store.stats()['count']}")


if __name__ == "__main__":
    main()
