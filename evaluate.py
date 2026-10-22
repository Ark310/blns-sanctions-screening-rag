"""Validation harness for the BLNS adjudication pipeline.

CAVEAT — directional, not authoritative: the "expected" disposition is derived by
a keyword heuristic over free-text analyst REMARKS (see ingest.verdict), not from
curated labels. Treat the agreement rate as a directional signal for tuning, not a
precise accuracy figure. A curated gold set would be needed for an authoritative number.
"""
import argparse

from app.config import get_settings
from app.llm import LLMClient
from app.pipeline import adjudicate
from models.adjudication import CaseInput
from ingest.ingest import load_rows, _parse_id, row_to_record
from ingest.verdict import extract_verdict
from ingest.parse import normalize_text
from rag.embeddings import Embedder
from rag.store import CorpusStore

_MAP = {
    "likely_not_match": "CLEAR",
    "likely_match": "FLAG",
    "pep": "REVIEW",
    "unclear": "REVIEW",
}



def _to_float(v):
    try:
        return float(v) if v is not None and str(v).strip() != "" else None
    except (TypeError, ValueError):
        return None


def row_to_caseinput(row: dict) -> CaseInput:
    """An export row as the old pipeline's input (was in app/api.py with /adjudicate/batch)."""
    rid = _parse_id(row.get("ID"))
    return CaseInput(
        id=rid,
        search_fields=row.get("SEARCH_FIELDS"),
        search_fields_value=row.get("SEARCH_FIELDS_VALUE"),
        xml_entity_name=row.get("XML_ENTITY_NAME"),
        xml_best_name=row.get("XML_BEST_NAME"),
        xml_full_name=row.get("XML_FULL_NAME"),
        xml_entity_score=_to_float(row.get("XML_ENTITY_SCORE")),
        xml_score=_to_float(row.get("XML_SCORE")),
        xml_listing=row.get("XML_LISTING"),
    )

def expected_disposition(verdict_label: str) -> str:
    """Map a historical analyst verdict label to a disposition for comparison."""
    return _MAP.get(verdict_label, "REVIEW")


def agreement_report(pairs) -> dict:
    n = len(pairs)
    agree = sum(1 for e, p in pairs if e == p)
    confusion: dict = {}
    for e, p in pairs:
        key = f"{e}->{p}"
        confusion[key] = confusion.get(key, 0) + 1
    return {
        "n": n,
        "agree": agree,
        "agreement_rate": (agree / n) if n else 0.0,
        "confusion": confusion,
    }


def run_evaluation(source_path, holdout_n, settings, *, llm=None, embedder=None) -> dict:
    rows = [r for r in load_rows(source_path) if _parse_id(r.get("ID")) is not None]
    holdout = rows[:holdout_n]
    corpus_rows = rows[holdout_n:]

    embedder = embedder or Embedder(settings.ollama_base_url, settings.embed_model)
    if llm is None:
        llm = LLMClient(
            settings.ollama_base_url, settings.llm_model,
            temperature=settings.llm_temperature, max_retries=settings.llm_max_retries,
        )

    # Build a leakage-free temp collection from the non-holdout rows.
    eval_collection = f"{settings.collection_name}_eval"
    store = CorpusStore(settings.chroma_dir, eval_collection, embedder)
    store.reset()  # guarantee no stale rows from a prior run (leakage-free)
    records = []
    for r in corpus_rows:
        rec = row_to_record(r)  # heuristic verdict labeling (offline)
        if rec.document.strip():
            records.append(rec)
    store.upsert(records)

    pairs = []
    per_case = []
    for r in holdout:
        expected = expected_disposition(extract_verdict(normalize_text(r.get("REMARKS"))).label)
        case = row_to_caseinput(r)
        result = adjudicate(case, llm=llm, store=store, settings=settings)
        pairs.append((expected, result.disposition))
        per_case.append({"id": case.id, "expected": expected,
                         "predicted": result.disposition, "confidence": result.confidence})

    report = agreement_report(pairs)
    report["per_case"] = per_case
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate adjudication vs historical verdicts.")
    parser.add_argument("--source", default="data_inbox/history_export.xlsx")
    parser.add_argument("--holdout", type=int, default=25)
    args = parser.parse_args()
    settings = get_settings()
    report = run_evaluation(args.source, args.holdout, settings)
    print(f"Holdout: {report['n']} cases")
    print(f"Agreement with historical verdicts: {report['agree']}/{report['n']} "
          f"= {report['agreement_rate']:.1%}")
    print("Confusion (expected->predicted):")
    for k, v in sorted(report["confusion"].items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
