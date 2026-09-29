"""Tests for /adjudicate/fastv4.1: Python reason checks, pattern precedents, the
flipped question with corroboration, the safety lock and the policy.
Fakes only; a temporary SQLite history."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.comparison import build_comparison_trace
from app.config import Settings
from app.deps import get_deps
from app.pipeline import parse_case
from app.pipeline_fastv4_1 import adjudicate_fastv4_1
from app.reason_checks import check_reason
from models.adjudication import CaseInput
from models.schemas import CaseRecord, RetrievedCase
from rag.history import HistoryStore


class FakeLLM:
    def __init__(self, *outputs):
        self._outputs, self.calls, self.prompts = list(outputs), 0, []

    def chat_json(self, system, user, schema, think=None):
        if self.calls >= len(self._outputs):
            raise AssertionError("LLM called but no output queued")
        self.prompts.append(user)
        out = self._outputs[self.calls]
        self.calls += 1
        if isinstance(out, Exception):
            raise out
        return schema.model_validate(out)


class FakeStore:
    class _E:
        model = "fake"

        def embed(self, texts):
            return [[0.1] for _ in texts]

    embedder = _E()

    def __init__(self, hits=()):
        self.hits, self.wheres = list(hits), []

    def query_embedding(self, emb, k, where=None):
        self.wheres.append(where)
        return self.hits[:k]


LISTING = "Listed Name: Maya Sharma  Country: Nepal  City: Kathmandu  "


def _case(value="Maya Sharma | Kathmandu | Nepal", fields="Name, City, Country", listing=LISTING, id="NEW"):
    return CaseInput(id=id, search_fields=fields, search_fields_value=value,
                     xml_entity_name="Maya Sharma", xml_listing=listing)


def _trace(c):
    return build_comparison_trace(c, parse_case(c))


def _seed(history, cid, verdict, name="MAYA SHARMA", country="NEPAL", listing=LISTING,
          remarks="NOT A MATCH, DIFFERENT LOCATION"):
    history.upsert([CaseRecord(id=cid, document=f"Screened party: {name}, {country}.",
                               metadata={"verdict": verdict, "remarks": remarks, "tags": ""})],
                   names={cid: name},
                   alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{name},{country}",
                                     entity_name="Maya Sharma", best_name=None, full_name=None,
                                     listing=listing, file_date="1/5/2026 8:35:04 PM")})


def _pattern(history, cid, verdict="likely_not_match", remarks="SAME NAME, NOT A MATCH, DIFFERENT LOCATION"):
    """A past alert on ANOTHER customer and another listing, returned by the vector store."""
    _seed(history, cid, verdict, name="JOHN OTHER", country="INDIA",
          listing="Listed Name: John Other  Country: India  ", remarks=remarks)
    return RetrievedCase(id=cid, document="x", distance=0.3, metadata={"verdict": verdict, "remarks": remarks})


@pytest.fixture
def history(tmp_path):
    return HistoryStore(str(tmp_path / "h.db"))


def _run(case, history, llm, store=None):
    return adjudicate_fastv4_1(case, llm=llm, store=store or FakeStore(), history=history,
                               settings=Settings(_env_file=None))


def _j(case_id=None, ours=False, applies=True):
    return {"evidence_ours": ours, "closest_case": case_id, "reason_applies": applies,
            "confidence": 0.8, "evidence": "e"}


# ---- Python reason checks ----------------------------------------------------------

def test_different_location_holds_when_the_location_differs():
    c = _case(value="Maya Sharma | Toronto | Canada")
    assert check_reason("NOT A MATCH, DIFFERENT LOCATION", _trace(c), c.xml_listing)["result"] == "holds"


def test_different_location_fails_when_the_location_matches():
    c = _case()
    assert check_reason("DIFFERENT LOCATION", _trace(c), c.xml_listing)["result"] == "fails"


def test_different_dob_checks_the_date():
    c = CaseInput(id="d", search_fields="Name, DOB", search_fields_value="Maya Sharma | 1970-01-01",
                  xml_entity_name="Maya Sharma", xml_listing="Listed Name: Maya Sharma  DOB: 1964-01-20  ")
    assert check_reason("NOT A MATCH DIFFERENT DATE OF BIRTH", _trace(c), c.xml_listing)["result"] == "holds"


def test_free_text_reason_is_not_checkable():
    c = _case()
    assert check_reason("LESS THAN 100K BOOKING PER YEAR", _trace(c), c.xml_listing)["result"] == "not_checkable"


# ---- safety lock and direct precedents ------------------------------------------------

def test_confirmed_same_customer_same_listing_is_never_cleared_and_skips_the_ai(history):
    _seed(history, "P1", "likely_match", remarks="POSITIVE MATCH")
    llm = FakeLLM()
    res = _run(_case(), history, llm)
    assert (res.disposition, res.rule_applied, res.llm_called) == ("REVIEW", "safety_confirmed_same_customer_and_listing", False)
    assert llm.calls == 0 and res.precedent_evidence["case_id"] == "P1"


def test_direct_cleared_reason_holds_clears(history):
    _seed(history, "P1", "likely_not_match", country="CANADA")
    c = _case(value="Maya Sharma | Toronto | Canada")              # location differs from the listing
    res = _run(c, history, FakeLLM(_j("P1")))
    assert (res.disposition, res.rule_applied, res.basis) == ("CLEAR", "direct_cleared_reason_holds", "direct")
    assert res.precedent_evidence["python_reason_check"]["result"] == "holds"


def test_direct_cleared_reason_fails_is_review_even_if_ai_disagrees(history):
    _seed(history, "P1", "likely_not_match")
    res = _run(_case(), history, FakeLLM(_j("P1", applies=True)))  # location matches now: Python says fails
    assert (res.disposition, res.rule_applied) == ("REVIEW", "direct_cleared_reason_fails")


# ---- the flipped question -------------------------------------------------------------

def test_evidence_ours_needs_a_corroborating_fact(history):
    _seed(history, "P1", "likely_not_match", remarks="BELOW THRESHOLD", name="JANE DOE")
    no_facts = _case(value="Maya Sharma | Nepal", fields="Name, Country",
                     listing="Listed Name: Maya Sharma  Country: Nepal  ")
    _seed(history, "P2", "likely_not_match", name="JANE DOE", listing=no_facts.xml_listing, remarks="BELOW THRESHOLD")
    res = _run(no_facts, history, FakeLLM(_j(None, ours=True)))
    assert res.rule_applied != "ai_evidence_ours"
    assert any("claim not counted" in t for t in res.trace)


def test_evidence_ours_with_a_matching_city_is_review(history):
    _seed(history, "P1", "likely_not_match", name="JANE DOE", remarks="BELOW THRESHOLD")
    res = _run(_case(), history, FakeLLM(_j(None, ours=True)))     # city Kathmandu = Kathmandu
    assert (res.disposition, res.rule_applied) == ("REVIEW", "ai_evidence_ours")


# ---- pattern precedents ------------------------------------------------------------------

def test_pattern_cleared_reason_holds_clears(history):
    hit = _pattern(history, "C1")
    c = _case(value="Maya Sharma | Pokhara | Nepal")                # same country, different city
    res = _run(c, history, FakeLLM(_j("C1")), FakeStore([hit]))
    assert res.comparison_trace.deterministic_score >= 0.80 and res.basis == "pattern"
    assert (res.disposition, res.rule_applied) == ("CLEAR", "pattern_cleared_reason_holds")
    assert res.precedent_evidence["python_reason_check"]["result"] == "holds"


def test_pattern_used_only_when_score_is_at_least_080(history):
    hit = _pattern(history, "C1")
    res = _run(_case(value="Maya Sharma | Toronto | Canada"), history, FakeLLM(), FakeStore([hit]))
    # Canada vs Nepal scores below 0.80 and there is no direct history -> fastv3 score clear
    assert res.gate == "score_below_threshold" and res.basis is None


def test_pattern_that_does_not_fit_is_dropped_then_name_only_by_rating(history):
    hit = _pattern(history, "C1")                                    # "different location"
    c = _case(value="Maya Sharma | Nepal", fields="Name, Country",
              listing="Listed Name: Maya Sharma  Country: Nepal  ")  # same location, name + country only
    store = FakeStore([hit])
    res = _run(c, history, FakeLLM(_j("C1")), store)
    assert res.basis == "pattern"
    assert (res.disposition, res.rule_applied) == ("CLEAR", "name_only_by_rating")     # rated Low
    assert store.wheres[0] == {"verdict": {"$in": ["likely_match", "likely_not_match", "pep"]}}


def test_name_only_medium_is_review(history):
    hit = _pattern(history, "C1")
    c = _case(value="Maya Sharma | Nepal", fields="Name, Country",
              listing="Listed Name: Maya Sharma  Country: Nepal  Position: Mayor of Kathmandu")  # PEP Medium
    res = _run(c, history, FakeLLM(_j(None)), FakeStore([hit]))
    assert (res.disposition, res.rule_applied, res.risk_rating) == ("REVIEW", "name_only_by_rating", "Medium")


def test_confirmed_pattern_on_another_customer_is_not_decisive(history):
    hit = _pattern(history, "C1", verdict="likely_match", remarks="POSITIVE MATCH")
    c = _case(value="Maya Sharma | Nepal", fields="Name, Country",
              listing="Listed Name: Maya Sharma  Country: Nepal  ")
    res = _run(c, history, FakeLLM(_j("C1")), FakeStore([hit]))
    assert res.rule_applied == "name_only_by_rating"


def test_llm_failure_is_review(history):
    _seed(history, "P1", "likely_not_match")
    assert _run(_case(), history, FakeLLM(RuntimeError("x"))).rule_applied == "ai_error"


# ---- API ------------------------------------------------------------------------------

@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv4_1_endpoint(history):
    _seed(history, "P1", "likely_match", remarks="POSITIVE MATCH")
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(), FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, City, Country", "search_fields_value": "Maya Sharma | Kathmandu | Nepal",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post("/adjudicate/fastv4.1", json=body).json()
        assert j["rule_applied"] == "safety_confirmed_same_customer_and_listing" and j["basis"] == "direct"
    finally:
        app.dependency_overrides.clear()
