"""Tests for /adjudicate/fastv4.2: the three goal rules on top of fastv4.1."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_fastv4_2 import adjudicate_fastv4_2
from models.adjudication import CaseInput
from models.schemas import CaseRecord, RetrievedCase
from rag.history import HistoryStore


class FakeLLM:
    def __init__(self, *outputs):
        self._outputs, self.calls = list(outputs), 0

    def chat_json(self, system, user, schema, think=None):
        if self.calls >= len(self._outputs):
            raise AssertionError("LLM called but no output queued")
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
        self.hits = list(hits)

    def query_embedding(self, emb, k, where=None):
        return self.hits[:k]


LISTING = "Listed Name: Maya Sharma  Country: Nepal  City: Kathmandu  "
OTHER_LISTING = "Listed Name: Maya Sharma  Country: India  "


def _case(value="Maya Sharma | Kathmandu | Nepal", fields="Name, City, Country", listing=LISTING):
    return CaseInput(id="NEW", search_fields=fields, search_fields_value=value,
                     xml_entity_name="Maya Sharma", xml_listing=listing)


def _seed(history, cid, verdict, name="MAYA SHARMA", listing=LISTING, remarks="PEP PERSON, UNLIKELY A MATCH"):
    history.upsert([CaseRecord(id=cid, document=f"Screened party: {name}, NEPAL.",
                               metadata={"verdict": verdict, "remarks": remarks, "tags": ""})],
                   names={cid: name},
                   alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{name},NEPAL",
                                     entity_name="Maya Sharma", best_name=None, full_name=None, listing=listing,
                                     file_date="1/5/2026 8:35:04 PM")})


def _pattern(history, cid, remarks="SAME NAME, NOT A MATCH, DIFFERENT LOCATION"):
    _seed(history, cid, "likely_not_match", name="JOHN OTHER", listing="Listed Name: John Other  Country: India  ",
          remarks=remarks)
    return RetrievedCase(id=cid, document="x", distance=0.3, metadata={"verdict": "likely_not_match", "remarks": remarks})


@pytest.fixture
def history(tmp_path):
    return HistoryStore(str(tmp_path / "h.db"))


def _run(case, history, llm, store=None):
    return adjudicate_fastv4_2(case, llm=llm, store=store or FakeStore(), history=history,
                               settings=Settings(_env_file=None))


def _j(case_id=None, ours=False, applies=False):
    return {"evidence_ours": ours, "closest_case": case_id, "reason_applies": applies, "confidence": 0.8, "evidence": "e"}


# ---- Rule 1 -----------------------------------------------------------------------------

def test_rule1_confirmed_on_another_listing_still_blocks_clear_without_ai(history):
    _seed(history, "P1", "likely_not_match")
    _seed(history, "P2", "likely_match", listing=OTHER_LISTING, remarks="POSITIVE MATCH")
    llm = FakeLLM()
    res = _run(_case(), history, llm)
    assert (res.disposition, res.rule_applied, res.llm_called) == ("REVIEW", "rule1_confirmed_same_customer", False)
    assert llm.calls == 0 and res.precedent_evidence["case_id"] == "P2"


def test_rule1_high_listing_flags(history):
    listing = LISTING + "Position: Entity listed on the OFAC SDN list"
    _seed(history, "P1", "pep", listing=listing, remarks="PEP")
    res = _run(_case(listing=listing), history, FakeLLM())
    assert res.disposition == "FLAG"


# ---- Rule 2 -----------------------------------------------------------------------------

def test_rule2_not_checkable_clearance_is_followed(history):
    _seed(history, "P1", "likely_not_match")                           # no checkable reason words
    res = _run(_case(), history, FakeLLM(_j("P1", applies=False)))     # the AI's doubt does not matter
    assert (res.disposition, res.rule_applied) == ("CLEAR", "rule2_direct_cleared_not_checkable")


def test_rule2_reason_that_fails_is_review(history):
    _seed(history, "P1", "likely_not_match", remarks="NOT A MATCH, DIFFERENT LOCATION")
    res = _run(_case(), history, FakeLLM(_j("P1", applies=True)))      # location matches now
    assert (res.disposition, res.rule_applied) == ("REVIEW", "rule2_direct_cleared_reason_fails")


def test_rule2_reason_that_holds_clears(history):
    _seed(history, "P1", "likely_not_match", remarks="NOT A MATCH, DIFFERENT LOCATION")
    res = _run(_case(value="Maya Sharma | Pokhara | Nepal"), history, FakeLLM(_j("P1")))
    assert (res.disposition, res.rule_applied) == ("CLEAR", "rule2_direct_cleared_holds")


def test_rule2_corroborated_evidence_ours_beats_the_clearance(history):
    _seed(history, "P1", "likely_not_match")
    res = _run(_case(), history, FakeLLM(_j("P1", ours=True)))         # city Kathmandu = Kathmandu
    assert (res.disposition, res.rule_applied) == ("REVIEW", "ai_evidence_ours")


def test_rule2_uncorroborated_evidence_ours_is_ignored(history):
    _seed(history, "P1", "likely_not_match")
    c = _case(value="Maya Sharma | Nepal", fields="Name, Country", listing="Listed Name: Maya Sharma  Country: Nepal  ")
    _seed(history, "P3", "likely_not_match", listing=c.xml_listing)
    res = _run(c, history, FakeLLM(_j("P3", ours=True)))
    assert res.disposition == "CLEAR" and "not counted" in res.rationale


# ---- Rule 3 -----------------------------------------------------------------------------

def test_rule3_pattern_clears_low(history):
    hit = _pattern(history, "C1")
    res = _run(_case(value="Maya Sharma | Pokhara | Nepal"), history, FakeLLM(_j("C1")), FakeStore([hit]))
    assert (res.basis, res.disposition, res.rule_applied) == ("pattern", "CLEAR", "rule3_pattern_cleared_low")


def test_rule3_pattern_does_not_clear_medium(history):
    hit = _pattern(history, "C1")
    listing = LISTING + "Position: Mayor of Kathmandu"                  # PEP -> Medium
    res = _run(_case(value="Maya Sharma | Pokhara | Nepal", listing=listing), history, FakeLLM(_j("C1")),
               FakeStore([hit]))
    assert (res.disposition, res.rule_applied, res.risk_rating) == ("REVIEW", "rule3_pattern_cleared_not_low", "Medium")


def test_name_only_by_rating_unchanged(history):
    hit = _pattern(history, "C1")
    c = _case(value="Maya Sharma | Nepal", fields="Name, Country", listing="Listed Name: Maya Sharma  Country: Nepal  ")
    res = _run(c, history, FakeLLM(_j("C1")), FakeStore([hit]))
    assert (res.disposition, res.rule_applied) == ("CLEAR", "name_only_by_rating")


# ---- API --------------------------------------------------------------------------------

@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv4_2_endpoint(history):
    _seed(history, "P1", "likely_match", remarks="POSITIVE MATCH")
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(), FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, City, Country", "search_fields_value": "Maya Sharma | Kathmandu | Nepal",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post("/adjudicate/fastv4.2", json=body).json()
        assert j["rule_applied"] == "rule1_confirmed_same_customer" and j["disposition"] == "REVIEW"
    finally:
        app.dependency_overrides.clear()
