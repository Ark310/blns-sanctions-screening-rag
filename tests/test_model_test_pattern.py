"""PATTERN model test (/adjudicate/modeltest/pattern-gpt-oss-20b): Python scores whitelisted alerts on the
entity name only (top 5); 90%+ go to the AI with the raw XML_LISTINGs and the analysts' notes; none -> REVIEW
without AI. Fakes only; a temporary SQLite history."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_model_test_pattern import (NUM_CTX, PASS_MARK, PATTERN_TESTS, TOP, adjudicate_pattern_model_test,
                                             entity_name_similarity)
from app.prompts_model_test_pattern import PATTERN_SYSTEM
from models.adjudication import CaseInput
from models.schemas import CaseRecord
from rag.history import HistoryStore

LISTING = "Listed Name: Pacific Financial Group  Country: United States  City: New York  "


class FakeLLM:
    def __init__(self, out=None, error=None):
        self.out, self.error, self.calls = out, error, []

    def chat_json_traced(self, system, user, schema, model=None, think=None, num_ctx=None, timeout=None):
        self.calls.append(dict(system=system, user=user, model=model, think=think, num_ctx=num_ctx))
        if self.error:
            raise self.error
        return schema.model_validate(self.out), dict(model=model, load_s=0.1, prompt_tokens=900, prompt_s=0.1,
                                                     output_tokens=50, output_s=2.0, total_s=2.5, thinking="t",
                                                     attempts=1)


def _seed(h, cid, customer, listed="Pacific Financial Group", note="legitimate US business, not the listed entity",
          listing=LISTING):
    h.upsert([CaseRecord(id=cid, document=f"Screened party: {customer}, US.",
                         metadata={"verdict": "likely_not_match", "remarks": note, "listed_name": listed})],
             names={cid: customer},
             alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{customer},United States",
                               entity_name=listed, best_name=None, full_name=None, listing=listing, file_date=None)})


@pytest.fixture
def history(tmp_path):
    h = HistoryStore(str(tmp_path / "h.db"))
    _seed(h, "W1", "Pacific Financial Services LLC")
    _seed(h, "W2", "Other Customer Inc", note="different company, not the listed entity")
    _seed(h, "X1", "Pacific Financial Services LLC", listed="National Bank of Peru",
          listing="Listed Name: National Bank of Peru  Country: Peru  ")
    return h


def _case(value="Pacific Financial Services | United States | Alabama", listing=LISTING):
    return CaseInput(id="NEW", search_fields="Name, Country, Province", search_fields_value=value,
                     xml_entity_type="Corporation", xml_entity_name="Pacific Financial Group", xml_listing=listing)


def _run(llm, history, case=None):
    return adjudicate_pattern_model_test("pattern-gpt-oss-20b", case or _case(), llm=llm, store=None, history=history,
                                         settings=Settings(_env_file=None))


def _j(decision="CLEAR", cited=("W1",)):
    return {"decision": decision, "cited_cases": list(cited), "confidence": 0.9, "reasoning": "r"}


def test_entity_name_similarity_is_the_lower_of_both_directions():
    assert entity_name_similarity("Pacific Financial Group", "Pacific Financial Group") == 1.0
    assert entity_name_similarity("Asia Trading", "ASIA SUN TRADING CO. LTD.") < PASS_MARK


def test_only_entity_names_90_or_more_go_to_the_ai_with_raw_listings_and_notes(history):
    llm = FakeLLM(_j())
    r = _run(llm, history)
    ids = {e["case_id"] for e in r.similar_whitelisted}
    assert ids == {"W1", "W2"}                                        # X1 (another entity name) is below 90%
    call = llm.calls[0]
    assert (call["system"], call["model"], call["think"], call["num_ctx"]) == (PATTERN_SYSTEM, "gpt-oss:20b", "low", NUM_CTX)
    assert call["user"].count("XML_LISTING:") == 3                    # the new hit + 2 whitelisted
    assert "legitimate US business" in call["user"] and "different company" in call["user"]


def test_the_same_customer_is_not_cleared_without_the_ai(history):
    llm = FakeLLM(_j("CLEAR", ["W1"]))
    r = _run(llm, history)
    assert len(llm.calls) == 1 and (r.disposition, r.rule_applied) == ("CLEAR", "fits_whitelisted_pattern")


def test_nothing_at_90_percent_is_review_without_ai(history):
    llm = FakeLLM(_j())
    other = "Listed Name: National Holdings Group  Country: United States  "
    r = _run(llm, history, CaseInput(id="N2", search_fields="Name, Country", search_fields_value="National Holdings Group | United States",
                                     xml_entity_name="National Holdings Group", xml_listing=other))
    assert (r.disposition, r.rule_applied, llm.calls) == ("REVIEW", "no_entity_name_90", [])


def test_top_five_only(tmp_path):
    h = HistoryStore(str(tmp_path / "h2.db"))
    for i in range(8):
        _seed(h, f"W{i:02}", f"Customer {i} Inc", listing=LISTING + f"Reference No.: {i}  ")
    llm = FakeLLM(_j("REVIEW", []))
    r = _run(llm, h)
    assert len(r.model_test["entity_scores"]) == TOP == 5 and len(r.similar_whitelisted) == 5


def test_identical_listing_and_note_are_merged(tmp_path):
    h = HistoryStore(str(tmp_path / "h3.db"))
    for i in range(3):
        _seed(h, f"S{i}", "Same Customer Inc")
    llm = FakeLLM(_j("REVIEW", []))
    _run(llm, h)
    assert "(x3)" in llm.calls[0]["user"] and llm.calls[0]["user"].count("XML_LISTING:") == 2


def test_a_clear_citing_nothing_shown_goes_to_review(history):
    r = _run(FakeLLM(_j("CLEAR", ["NOPE"])), history)
    assert (r.disposition, r.rule_applied) == ("REVIEW", "clear_without_valid_citation")


def test_review_from_the_ai_stays_review(history):
    assert _run(FakeLLM(_j("REVIEW", [])), history).rule_applied == "does_not_fit_pattern"


def test_a_failed_ai_call_is_review(history):
    r = _run(FakeLLM(error=RuntimeError("down")), history)
    assert (r.disposition, r.rule_applied) == ("REVIEW", "ai_error") and "down" in r.model_test["error"]


@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_pattern_endpoint(history):
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(_j()), None, history)
    try:
        body = dict(id="A1", search_fields="Name, Country, Province",
                    search_fields_value="Pacific Financial Services | United States | Alabama",
                    xml_entity_type="Corporation", xml_entity_name="Pacific Financial Group", xml_listing=LISTING)
        j = TestClient(app).post("/adjudicate/modeltest/pattern-gpt-oss-20b", json=body).json()
        assert j["disposition"] == "CLEAR" and j["model_test"]["label"] == PATTERN_TESTS["pattern-gpt-oss-20b"]["label"]
    finally:
        app.dependency_overrides.clear()
