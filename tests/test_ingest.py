import pytest
import openpyxl

from ingest.ingest import HEADERS, load_rows, row_to_record, ingest_file, _parse_id
from rag.store import CorpusStore


def _make_xlsx(path, include_fragment=False, include_blank_doc=False):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(HEADERS)
    ws.append([
        5100101, 510202, 5100303,
        "Beneficiary Name,Beneficiary Country,Beneficiary City",
        "ACME CORP,COSTA RICA,SAN JOSE",
        "Transportes del Sol, S.A.", 99, "Transportes del Sol, S.A.",
        "Transportes del Sol, S.A.", 98,
        "WorldCompliance", "2/24/2026",
        "Entity   Name: Transportes del Sol, S.A.   Reference No.:4200101   "
        "Notes:raided for tax evasion.   Country: Costa Rica   ",
        "ADVERSE MEDIA, LIKELY NOT A MATCH, DIFFERENT LOCATION",
    ])
    ws.append([None] * len(HEADERS))  # empty row must be skipped
    if include_fragment:
        fragment = [None] * len(HEADERS)
        fragment[0] = (
            "nesota Country: USA   Notes: continuation of a wrapped remarks "
            "cell that spilled onto its own physical row   "
        )
        ws.append(fragment)
    if include_blank_doc:
        # Valid numeric ID but every field that feeds build_case_text is
        # blank, so build_case_text(...) yields "" -- a degenerate row that
        # must be skipped rather than embedded as an empty document.
        blank = [None] * len(HEADERS)
        blank[0] = 9999999
        ws.append(blank)
    wb.save(path)


def test_load_rows_skips_empty(tmp_path):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p)
    rows = load_rows(str(p))
    assert len(rows) == 1
    assert rows[0]["ID"] == 5100101


def test_row_to_record_builds_document_and_metadata(tmp_path):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p)
    row = load_rows(str(p))[0]
    rec = row_to_record(row)
    assert rec.id == "5100101"
    assert "Transportes del Sol" in rec.document
    assert "tax evasion" in rec.document.lower()
    assert rec.metadata["verdict"] == "likely_not_match"
    assert "different location" in rec.metadata["tags"]
    assert rec.metadata["reference_no"] == "4200101"
    assert "LIKELY NOT A MATCH" in rec.metadata["remarks"]


def test_ingest_file_populates_store(tmp_path, fake_embedder):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p)
    store = CorpusStore(str(tmp_path / "chroma"), "coll", fake_embedder)
    summary = ingest_file(str(p), store)
    assert summary.upserted == 1
    assert store.stats()["count"] == 1
    hits = store.query("tax evasion costa rica", k=1)
    assert hits[0].metadata["verdict"] == "likely_not_match"


@pytest.mark.parametrize(
    "value,expected",
    [
        (5100101, "5100101"),
        (5100101.0, "5100101"),
        ("5100101", "5100101"),
        ("5100101.0", "5100101"),
        ("nesota Country: USA   Notes: continuation of a wrapped remarks cell", None),
        (None, None),
    ],
)
def test_parse_id(value, expected):
    assert _parse_id(value) == expected


def test_load_rows_includes_spillover_fragment_row_as_raw_row(tmp_path):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p, include_fragment=True)
    rows = load_rows(str(p))
    assert len(rows) == 2
    assert rows[1]["ID"].startswith("nesota Country")


def test_ingest_file_skips_spillover_fragment_row(tmp_path, fake_embedder):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p, include_fragment=True)
    store = CorpusStore(str(tmp_path / "chroma_frag"), "coll_frag", fake_embedder)
    summary = ingest_file(str(p), store)
    assert summary.upserted == 1
    assert summary.skipped >= 1
    assert store.stats()["count"] == 1


def test_ingest_file_skips_blank_document_rows(tmp_path, fake_embedder):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p, include_blank_doc=True)
    store = CorpusStore(str(tmp_path / "chroma_blank"), "coll_blank", fake_embedder)
    summary = ingest_file(str(p), store)
    # only the one real row has a non-blank document; the all-blank row
    # (valid id, empty build_case_text) must be skipped, not embedded.
    assert summary.upserted == 1
    assert summary.skipped >= 1
    assert store.stats()["count"] == 1
