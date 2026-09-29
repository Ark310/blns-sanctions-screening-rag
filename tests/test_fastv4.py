"""Tests for /adjudicate/fastv4: precedents from the same listing or the same
customer, the THEN vs NOW table, the single LLM call and the precedent policy.
Fakes only (no real LLM / Ollama / Chroma); a temporary SQLite history.
"""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_fastv4 import GATE_PRECEDENT, adjudicate_fastv4, find_precedents
from app.comparison import build_comparison_trace
from app.pipeline import parse_case
from models.adjudication import CaseInput
from models.schemas import CaseRecord
from rag.history import HistoryStore, listing_fingerprint


class FakeLLM:
    def __init__(self, *outputs):
        self._outputs, self.calls, self.prompts, self.think = list(outputs), 0, [], []

    def chat_json(self, system, user, schema, think=None):
        if self.calls >= len(self._outputs):
            raise AssertionError("LLM called but no output queued")
        self.prompts.append(user)
        self.think.append(think)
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

    def query_embedding(self, emb, k, where=None):
        return []


LISTING = "Listed Name: Maya Sharma  Country: Nepal  Notes: Political Party: Communist Party of Nepal"


def _case(name="Maya Sharma", country="Canada", listing=LISTING, id="NEW"):
    return CaseInput(id=id, search_fields="Name, Country", search_fields_value=f"{name}, {country}",
                     xml_entity_name="Maya Sharma", xml_listing=listing)


def _seed(history, cid, verdict, name="MAYA SHARMA", country="CANADA", listing=LISTING,
          remarks="LIKELY NOT A MATCH, DIFFERENT LOCATION", tags="different location"):
    history.upsert(
        [CaseRecord(id=cid, document=f"Screened party: {name}, {country}. Matched listed entity: Maya Sharma.",
                    metadata={"verdict": verdict, "remarks": remarks, "tags": tags})],
        names={cid: name},
        alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{name},{country}",
                          entity_name="Maya Sharma", best_name=None, full_name=None, listing=listing,
                          file_date="1/5/2026 8:35:04 PM")})


@pytest.fixture
def history(tmp_path):
    return HistoryStore(str(tmp_path / "h.db"))


def _run(case, history, llm):
    return adjudicate_fastv4(case, llm=llm, store=FakeStore(), history=history,
                             settings=Settings(_env_file=None))


def _j(case_id, applies=True, conf=0.9):
    return {"closest_case": case_id, "reason_applies": applies, "confidence": conf, "evidence": "e"}


# ---- finding precedents -----------------------------------------------------------

def test_same_listing_different_customer_is_found(history):
    _seed(history, "P1", "likely_not_match", name="JOHN DOE")
    c = _case()
    ps = find_precedents(c, build_comparison_trace(c, parse_case(c)), history)
    assert [(p["id"], p["relation"]) for p in ps] == [("P1", "same listing, different customer")]


def test_same_customer_different_listing_is_found(history):
    _seed(history, "P2", "likely_not_match", listing="Listed Name: Maya Sharma  Country: India")
    c = _case()
    ps = find_precedents(c, build_comparison_trace(c, parse_case(c)), history)
    assert [(p["id"], p["relation"]) for p in ps] == [("P2", "same customer, different listing")]


def test_listing_fingerprint_ignores_spacing_and_case():
    assert listing_fingerprint("Maya", None, None, "Country:  Nepal") == listing_fingerprint("MAYA", "", "", "country: nepal")


def test_then_vs_now_table_marks_what_changed(history):
    _seed(history, "P1", "likely_not_match", country="INDIA")
    c = _case(country="Canada")
    p = find_precedents(c, build_comparison_trace(c, parse_case(c)), history)[0]
    country = next(r for r in p["table"] if r["field"] == "Country")
    assert "INDIA" in country["then"] and "Canada" in country["now"] and country["changed"]


# ---- the policy ---------------------------------------------------------------------

def test_cleared_precedent_whose_reason_applies_clears_at_any_rating(history):
    listing = LISTING + "  Position: Entity listed on the OFAC SDN list"           # High
    _seed(history, "P1", "likely_not_match", listing=listing)
    llm = FakeLLM(_j("P1", True))
    res = _run(_case(listing=listing), history, llm)
    assert res.risk_rating == "High"
    assert (res.disposition, res.rule_applied, res.gate) == ("CLEAR", "precedent_cleared_reason_applies", GATE_PRECEDENT)
    assert llm.think == [False] and res.cited_case_ids == ["P1"]
    ev = res.precedent_evidence
    assert ev["case_id"] == "P1" and "DIFFERENT LOCATION" in ev["analyst_remark"] and ev["then_vs_now"]


def test_cleared_precedent_whose_reason_no_longer_holds_is_review(history):
    _seed(history, "P1", "likely_not_match")
    res = _run(_case(), history, FakeLLM(_j("P1", False)))
    assert (res.disposition, res.rule_applied) == ("REVIEW", "precedent_cleared_reason_changed")


@pytest.mark.parametrize("extra, disp, rule", [
    ("", "REVIEW", "precedent_confirmed_review"),
    ("  Position: Entity listed on the OFAC SDN list", "FLAG", "precedent_confirmed_high_flag"),
])
def test_confirmed_precedent_reviews_or_flags(history, extra, disp, rule):
    _seed(history, "P1", "likely_match", listing=LISTING + extra, remarks="POSITIVE MATCH", tags="")
    res = _run(_case(listing=LISTING + extra), history, FakeLLM(_j("P1", True)))
    assert (res.disposition, res.rule_applied) == (disp, rule)


def test_ai_picks_the_closer_case_when_past_decisions_disagree(history):
    _seed(history, "P1", "likely_not_match")
    _seed(history, "P2", "likely_match", name="MAYA SHARMA", country="NEPAL", remarks="POSITIVE MATCH", tags="")
    res = _run(_case(), history, FakeLLM(_j("P1", True)))
    assert res.disposition == "CLEAR" and set(res.precedents_considered) >= {
        "P1 (likely_not_match, same listing and same customer)"}


def test_invented_or_unclear_case_is_review(history):
    _seed(history, "P1", "likely_not_match")
    _seed(history, "U1", "unclear", name="JANE DOE")
    assert _run(_case(), history, FakeLLM(_j("NOPE"))).rule_applied == "precedent_none_chosen"
    assert _run(_case(), history, FakeLLM(_j("U1"))).rule_applied == "precedent_none_chosen"


def test_precedent_path_runs_even_below_the_score_threshold(history):
    _seed(history, "P1", "likely_not_match")
    c = _case()                                            # Canada vs Nepal: score 0.75
    res = _run(c, history, FakeLLM(_j("P1", True)))
    assert res.comparison_trace.deterministic_score < 0.80 and res.gate == GATE_PRECEDENT


def test_no_reusable_precedent_follows_fastv3(history):
    _seed(history, "U1", "unclear")
    res = _run(_case(), history, FakeLLM())                # 0.75 -> v3 score clear, no LLM
    assert res.gate == "score_below_threshold" and res.precedent_evidence is None
    assert res.trace[0].startswith("precedents: none reusable")


def test_llm_failure_is_review(history):
    _seed(history, "P1", "likely_not_match")
    assert _run(_case(), history, FakeLLM(RuntimeError("x"))).rule_applied == "ai_error"


def test_prompt_shows_analyst_words_and_then_now(history):
    _seed(history, "P1", "likely_not_match")
    llm = FakeLLM(_j("P1"))
    _run(_case(), history, llm)
    p = llm.prompts[0]
    assert "[case_id=P1] verdict=likely_not_match - REUSABLE" in p
    assert "DIFFERENT LOCATION" in p and "THEN vs NOW" in p


# ---- API ----------------------------------------------------------------------------

@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv4_endpoint_returns_the_evidence(history):
    _seed(history, "P1", "likely_not_match")
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(_j("P1")),
                                                       FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, Country", "search_fields_value": "Maya Sharma, Canada",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post("/adjudicate/fastv4", json=body).json()
        assert j["disposition"] == "CLEAR" and j["precedent_evidence"]["case_id"] == "P1"
        assert j["precedents_considered"]
    finally:
        app.dependency_overrides.clear()
