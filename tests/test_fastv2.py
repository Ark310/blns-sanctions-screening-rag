"""Tests for /adjudicate/fastv2: the score gate, the SQLite history and the
embedding cache. /adjudicate/fast is covered by its own tests and must not change.

No real LLM, Ollama or Chroma: fakes throughout, and a temporary SQLite file.
"""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_fastv2 import (
    GATE_BELOW_THRESHOLD, GATE_PRIOR_CONFIRMED, adjudicate_fastv2, auto_clear_confidence,
)
from models.adjudication import CaseInput
from models.schemas import CaseRecord, RetrievedCase
from rag.history import HISTORY_SAME_ENTITY, HistoryStore, name_from_search_fields


# ---- fakes ----------------------------------------------------------------------

class FakeLLM:
    def __init__(self, outputs=()):
        self._outputs, self.calls = list(outputs), 0

    def chat_json(self, system, user, schema, think=None):
        if self.calls >= len(self._outputs):
            raise AssertionError("LLM called but no output queued")
        payload = self._outputs[self.calls]
        self.calls += 1
        return schema.model_validate(payload)


class FakeEmbedder:
    model = "fake-embed"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeStore:
    def __init__(self, retrieved=()):
        self._retrieved = list(retrieved)
        self.embedder = FakeEmbedder()
        self.queries = 0

    def query(self, text, k, where=None):
        raise AssertionError("fastv2 must query with the cached embedding")

    def query_embedding(self, emb, k, where=None):
        self.queries += 1
        return self._retrieved

    def stats(self):
        return {"count": 0, "collection": "blns_history"}


def _doc(party):
    return f"Screened party: {party}. Matched listed entity: X."


@pytest.fixture
def history(tmp_path):
    h = HistoryStore(str(tmp_path / "history.db"))
    h.upsert([
        CaseRecord(id="100", document=_doc("DAVID JOHN BLAKE, 1 MAIN ST, CANADA"),
                   metadata={"verdict": "likely_match"}),
        CaseRecord(id="101", document=_doc("MICHAEL, GRAVES, 99 DUNMORE PARK ROAD, CANADA"),
                   metadata={"verdict": "likely_not_match"}),
        CaseRecord(id="102", document=_doc("MICHAEL, JOHNSON, 5 ELM, CANADA"),
                   metadata={"verdict": "likely_match"}),
    ], names={"101": "MICHAEL GRAVES", "102": "MICHAEL JOHNSON"})
    return h


def _case(name, country="Canada", listed="Maya Sharma", listed_country=None, id="T1"):
    listing = f"Listed Name: {listed}  "
    if listed_country:
        listing += f"Country: {listed_country}  "
    return CaseInput(id=id, search_fields="Name, Country", search_fields_value=f"{name} | {country}",
                     xml_entity_name=listed, xml_listing=listing)


def _run(case, history, llm=None, store=None):
    return adjudicate_fastv2(case, llm=llm or FakeLLM(), store=store or FakeStore(),
                             history=history, settings=Settings(_env_file=None))


# ---- history: names, lookup, cache -----------------------------------------------

@pytest.mark.parametrize("fields, values, want", [
    ("First Name,Last Name,Street Address,Country", "MICHAEL,GRAVES,99 DUNMORE,CANADA", "MICHAEL GRAVES"),
    ("Name,Street Address,Country", "MAYA SHARMA,2528 AVENUE,CANADA", "MAYA SHARMA"),
    ("Beneficiary Name,Beneficiary Address 1", "ACME LTD,1 ROAD", "ACME LTD"),
    ("Name,Country", "ONLY ONE VALUE", ""),                    # cannot align
    (None, None, ""),
])
def test_name_from_search_fields(fields, values, want):
    assert name_from_search_fields(fields, values) == want


def test_first_last_layout_is_stored_as_the_full_name(history):
    """'MICHAEL, GRAVES, ...' must not be stored as just 'MICHAEL'."""
    assert [r.id for r in history.same_entity("Michael Graves")] == ["101"]
    assert history.same_entity("Michael Jordan") == []


def test_same_entity_threshold_is_095():
    assert HISTORY_SAME_ENTITY == pytest.approx(0.95)


def test_same_entity_reads_every_case_not_a_top_k(tmp_path):
    h = HistoryStore(str(tmp_path / "h.db"))
    h.upsert([CaseRecord(id=str(i), document=_doc(f"JANE DOE, {i} ST"),
                         metadata={"verdict": "likely_not_match"}) for i in range(12)])
    assert len(h.same_entity("Jane Doe")) == 12


def test_spacing_and_punctuation_variants_link(history):
    assert [r.id for r in history.same_entity("DAVID JOHN  BLAKE")] == ["100"]


def test_different_people_do_not_link(history):
    assert history.same_entity("David Bryce") == []
    assert history.same_entity("Michael John Jackson") == []     # ~ Michael Johnson 0.94


def test_upsert_is_idempotent(history):
    before = history.count()
    history.upsert([CaseRecord(id="100", document=_doc("DAVID JOHN BLAKE, 1 MAIN ST"),
                               metadata={"verdict": "likely_match"})])
    assert history.count() == before


def test_embedding_cache_calls_the_embedder_once(history):
    emb = FakeEmbedder()
    a = history.cached_embedding("same text", emb)
    b = history.cached_embedding("same text", emb)
    assert a == b and emb.calls == 1
    history.cached_embedding("other text", emb)
    assert emb.calls == 2


# ---- the score gate ----------------------------------------------------------------

@pytest.mark.parametrize("score, want", [(0.79, 0.51), (0.75, 0.53), (0.65, 0.59),
                                         (0.50, 0.68), (0.0, 0.99), (-0.5, 0.99)])
def test_auto_clear_confidence_formula(score, want):
    assert auto_clear_confidence(score) == pytest.approx(want, abs=0.005)


def test_below_threshold_clears_without_the_llm(history):
    llm, store = FakeLLM(), FakeStore()
    # identical name, different country: 1.00 - 0.25 = 0.75
    res = _run(_case("maya sharma", "Canada", listed_country="Nepal"), history, llm, store)
    assert res.disposition == "CLEAR"
    assert res.llm_called is False and res.gate == GATE_BELOW_THRESHOLD
    assert llm.calls == 0 and store.queries == 0
    assert res.confidence == pytest.approx(0.53, abs=0.005)
    assert res.match_quality.is_match is False and res.risk is None
    assert "0.7500 is below the 0.80" in res.rationale
    assert "Country: -0.25 mismatch" in res.rationale
    assert "High-risk country: +0.00 (Canada not on the high-risk list)" in res.rationale
    assert "not sent to the LLM" in res.rationale
    assert any("LLM not called" in t for t in res.trace)


def test_exact_name_below_threshold_still_clears(history):
    """By decision: no exemption for an exact name."""
    res = _run(_case("maya sharma", "Canada", listed_country="Nepal"), history)
    assert res.comparison_trace.comparisons[0].score_contribution == 1.0
    assert res.disposition == "CLEAR"


def test_name_below_floor_reason_says_so(history):
    res = _run(_case("zagestudios", "South Africa", listed="Republic of Bulgaria"), history)
    assert res.disposition == "CLEAR" and res.llm_called is False
    assert "too dissimilar" in res.rationale
    assert "not evaluated" in res.rationale


def test_prior_confirmed_hit_below_threshold_is_review(history):
    res = _run(_case("david john blake", "Canada", listed="David John Blake",
                     listed_country="Nepal"), history)
    assert res.comparison_trace.deterministic_score < 0.80
    assert res.disposition == "REVIEW"
    assert res.confidence == 0.0
    assert res.llm_called is False and res.gate == GATE_PRIOR_CONFIRMED
    assert res.cited_case_ids == ["100"]
    assert "previously confirmed" in res.rationale


def test_prior_unconfirmed_history_still_clears_and_is_named(history):
    res = _run(_case("michael graves", "Canada", listed="Michael Graves",
                     listed_country="Nepal"), history)
    assert res.disposition == "CLEAR"
    assert "case 101 (likely_not_match)" in res.rationale
    assert [p.id for p in res.precedents] == ["101"]


# ---- at or above the threshold: the LLM path -----------------------------------------

_MAR_NON_MATCH = {"match": {"level": "Low", "is_match": False, "rationale": "m"},
                  "risk": {"category": "Adverse Media", "level": "Medium", "rationale": "r"}}
_MAR_LOW_MATCH = {"match": {"level": "Low", "is_match": True, "rationale": "m"},
                  "risk": {"category": "PEP", "level": "Medium", "rationale": "r"}}
_FD = {"disposition": "REVIEW", "confidence": 0.6, "cited_case_ids": [], "rationale": "fd"}


def test_at_threshold_goes_to_the_llm_with_a_cached_embedding(history):
    llm, store = FakeLLM([_MAR_LOW_MATCH, _FD]), FakeStore()
    res = _run(_case("maya sharma", "Canada", listed_country="Canada"), history, llm, store)
    assert res.comparison_trace.deterministic_score >= 0.80
    assert res.llm_called is True and res.gate is None
    assert llm.calls == 2 and store.queries == 1
    assert res.disposition == "REVIEW"
    _run(_case("maya sharma", "Canada", listed_country="Canada"), history,
         FakeLLM([_MAR_LOW_MATCH, _FD]), store)
    assert store.embedder.calls == 1            # second request reused the embedding


def test_llm_non_match_contradicting_sqlite_history_is_review(history):
    """The prior confirmed case comes from SQLite, not from the retrieved top-k."""
    llm = FakeLLM([_MAR_NON_MATCH, _FD])
    res = _run(_case("david john blake", "Canada", listed="David John Blake",
                     listed_country="Canada"), history, llm, FakeStore(retrieved=[]))
    assert res.disposition == "REVIEW" and res.cited_case_ids == ["100"]
    assert "previously adjudicated as a genuine match" in res.rationale


def test_llm_non_match_without_history_clears_with_model_confidence(history):
    llm = FakeLLM([_MAR_NON_MATCH, {"confidence": 0.7, "rationale": "different"}])
    res = _run(_case("maya sharma", "Canada", listed_country="Canada"), history, llm)
    assert res.disposition == "CLEAR" and res.confidence == 0.7 and res.llm_called is True


def test_country_risk_never_in_llm_field_lists(history):
    res = _run(_case("maya sharma", "Iran", listed_country="Iran"), history,
               FakeLLM([_MAR_LOW_MATCH, _FD]))
    assert "country_risk" not in res.match_quality.agreeing_fields
    assert "country_risk" not in res.match_quality.differing_fields


# ---- API -----------------------------------------------------------------------------

@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv2_endpoint_returns_the_new_fields(history):
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(),
                                                       FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, Country",
                "search_fields_value": "maya sharma | Canada",
                "xml_entity_name": "Maya Sharma",
                "xml_listing": "Listed Name: Maya Sharma  Country: Nepal  "}
        r = TestClient(app).post("/adjudicate/fastv2", json=body)
        assert r.status_code == 200
        j = r.json()
        assert j["disposition"] == "CLEAR" and j["llm_called"] is False
        assert j["gate"] == GATE_BELOW_THRESHOLD and "comparison_trace" in j
        r = TestClient(app).post("/adjudicate/fastv2", json=[body, dict(body, id="A2")])
        assert [x["id"] for x in r.json()] == ["A1", "A2"]
    finally:
        app.dependency_overrides.clear()


def test_fast_response_is_unchanged_no_new_fields():
    from models.adjudication import FastAdjudicationResult
    assert "llm_called" not in FastAdjudicationResult.model_fields
    assert "gate" not in FastAdjudicationResult.model_fields
