import io
from dataclasses import dataclass

import openpyxl
from fastapi.testclient import TestClient

from app.api import app, row_to_caseinput
from app.deps import get_deps
from app.config import Settings
from ingest.ingest import HEADERS
from models.adjudication import AdjudicationResult, MatchQuality


@dataclass
class FakeDeps:
    settings: object
    llm: object
    store: object


def _xlsx_bytes(n_valid=2, include_fragment=True):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(HEADERS)
    for i in range(n_valid):
        ws.append([1000 + i, 1, 1, "Beneficiary Name", f"ACME {i}",
                   "Acme S.A.", 98, "Acme S.A.", "Acme S.A.", 98,
                   "WC", "1/1/2026", "Name: Acme S.A.   Notes:x.   ", "REMARK"])
    if include_fragment:
        ws.append(["spillover listing text", "remark tail"] + [None] * (len(HEADERS) - 2))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_row_to_caseinput_maps_fields():
    row = {h: None for h in HEADERS}
    row["ID"] = 1000
    row["SEARCH_FIELDS_VALUE"] = "ACME"
    row["XML_ENTITY_NAME"] = "Acme S.A."
    row["XML_SCORE"] = 98
    ci = row_to_caseinput(row)
    assert ci.id == "1000" and ci.search_fields_value == "ACME"
    assert ci.xml_entity_name == "Acme S.A." and ci.xml_score == 98.0


def test_batch_adjudicates_valid_rows_only(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    files = {"file": ("cases.xlsx", _xlsx_bytes(n_valid=2, include_fragment=True),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    r = client.post("/adjudicate/batch", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2                    # fragment row skipped
    assert {b["id"] for b in body} == {"1000", "1001"}
    app.dependency_overrides.clear()


def test_batch_isolates_per_row_failures(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod

    def _fake_adjudicate(case, *, llm, store, settings):
        if case.id == "1001":
            raise RuntimeError("boom")
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                   match_quality=mq, rationale="c", trace=[])

    monkeypatch.setattr(api_mod, "adjudicate", _fake_adjudicate)
    client = TestClient(app)
    files = {"file": ("cases.xlsx", _xlsx_bytes(n_valid=2, include_fragment=False),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    r = client.post("/adjudicate/batch", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2
    assert {b["id"] for b in body} == {"1000", "1001"}
    failed = next(b for b in body if b["id"] == "1001")
    assert failed["disposition"] == "REVIEW"
    assert failed["confidence"] == 0.0
    ok = next(b for b in body if b["id"] == "1000")
    assert ok["disposition"] == "CLEAR"
    app.dependency_overrides.clear()


def test_batch_respects_max_rows(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    files = {"file": ("cases.xlsx", _xlsx_bytes(n_valid=5, include_fragment=False),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    r = client.post("/adjudicate/batch", params={"max_rows": 3}, files=files)
    assert r.status_code == 200
    assert len(r.json()) == 3
    app.dependency_overrides.clear()
