"""PATTERN model test (/adjudicate/modeltest/pattern-gpt-oss-20b): past whitelistings of the
same listed entity + the analysts' notes; the AI decides CLEAR / REVIEW. Fakes only."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_model_test_pattern import MAX_ENTRIES, NUM_CTX, PATTERN_TESTS, adjudicate_pattern_model_test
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
        return schema.model_validate(self.out), dict(model=model, load_s=0.1, prompt_tokens=700, prompt_s=0.1,
                                                     output_tokens=50, output_s=2.0, total_s=2.5, thinking="t",
                                                     attempts=1)


def _seed(h, cid, customer, listed="Pacific Financial Group", note="legitimate US business, not the listed entity"):
    h.upsert([CaseRecord(id=cid, document=f"Screened party: {customer}, US.",
                         metadata={"verdict": "likely_not_match", "remarks": note, "listed_name": listed})],
             names={cid: customer},
             alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{customer},United States",
                               entity_name=listed, best_name=None, full_name=None, listing=LISTING, file_date=None)})


@pytest.fixture
def history(tmp_path):
    h = HistoryStore(str(tmp_path / "h.db"))
    _seed(h, "W1", "Pacific Financial Services LLC")
    _seed(h, "W2", "Other Customer Inc")                                    # same listing, another customer
    _seed(h, "X1", "Pacific Financial Services LLC", listed="Totally Different Bank")   # other listing
    return h


def _case(value="Pacific Financial Services | United States | Alabama", listing=LISTING):
    return CaseInput(id="NEW", search_fields="Name, Country, Province", search_fields_value=value,
                     xml_entity_type="Corporation", xml_entity_name="Pacific Financial Group", xml_listing=listing)


def _run(llm, history, case=None):
    return adjudicate_pattern_model_test("pattern-gpt-oss-20b", case or _case(), llm=llm, store=None, history=history,
                                         settings=Settings(_env_file=None))


def _j(decision="CLEAR", cited=("W1",)):
    return {"decision": decision, "cited_cases": list(cited), "confidence": 0.9, "reasoning": "r"}


NEW_CUSTOMER = "Pacific Financial Partners Inc | United States | Alabama"


def test_the_same_customer_already_whitelisted_is_clear_without_ai(history):
    llm = FakeLLM(_j())
    r = _run(llm, history)                       # Pacific Financial Services ~ Pacific Financial Services LLC
    assert (r.disposition, r.rule_applied, llm.calls) == ("CLEAR", "same_customer_whitelisted_before", [])
    assert r.cited_case_ids == ["W1"]


def test_the_pattern_is_every_whitelisting_of_the_same_listed_entity(history):
    llm = FakeLLM(_j())
    r = _run(llm, history, _case(NEW_CUSTOMER))
    ids = [e["case_id"] for e in r.similar_whitelisted]
    assert set(ids) == {"W1", "W2"}                                          # X1 is another listing
    call = llm.calls[0]
    assert (call["system"], call["model"], call["think"], call["num_ctx"]) == (PATTERN_SYSTEM, "gpt-oss:20b", "low", NUM_CTX)
    assert "legitimate US business" in call["user"] and "NEW HIT" in call["user"]


def test_identical_notes_of_the_same_customer_are_merged(tmp_path):
    h = HistoryStore(str(tmp_path / "h3.db"))
    for i in range(3):
        _seed(h, f"S{i}", "Same Customer Inc")
    llm = FakeLLM(_j("REVIEW", []))
    _run(llm, h, _case(NEW_CUSTOMER))
    assert llm.calls[0]["user"].count("customer Same Customer Inc") == 1 and "(x3)" in llm.calls[0]["user"]


def test_a_cited_clear_whitelists_the_hit(history):
    r = _run(FakeLLM(_j("CLEAR", ["W1"])), history, _case(NEW_CUSTOMER))
    assert (r.disposition, r.rule_applied, r.cited_case_ids) == ("CLEAR", "fits_whitelisted_pattern", ["W1"])


def test_a_clear_citing_nothing_shown_goes_to_review(history):
    r = _run(FakeLLM(_j("CLEAR", ["NOPE"])), history, _case(NEW_CUSTOMER))
    assert (r.disposition, r.rule_applied) == ("REVIEW", "clear_without_valid_citation")


def test_review_from_the_ai_stays_review(history):
    assert _run(FakeLLM(_j("REVIEW", [])), history, _case(NEW_CUSTOMER)).rule_applied == "does_not_fit_pattern"


def test_no_whitelisted_pattern_is_review_without_ai(history):
    llm = FakeLLM(_j())
    other = "Listed Name: Unknown Holdings  Country: Peru  "
    r = _run(llm, history, CaseInput(id="N2", search_fields="Name", search_fields_value="Unknown Holdings",
                                     xml_entity_name="Unknown Holdings", xml_listing=other))
    assert (r.disposition, r.rule_applied, llm.calls) == ("REVIEW", "no_whitelisted_pattern", [])


def test_no_field_checks_are_sent_to_the_ai(history):
    llm = FakeLLM(_j())
    _run(llm, history, _case(NEW_CUSTOMER))
    assert "STILL HOLDS" not in llm.calls[0]["user"] and "Country: ours" not in llm.calls[0]["user"]


def test_same_name_but_a_different_listed_entity_is_not_the_pattern(tmp_path):
    # identical listed name, but the listings describe different entities (different countries)
    h = HistoryStore(str(tmp_path / "h4.db"))
    other = "Listed Name: Pacific Financial Group  Country: Peru  City: Lima  "
    h.upsert([CaseRecord(id="P1", document="Screened party: Some Customer Inc, US.",
                         metadata={"verdict": "likely_not_match", "remarks": "not the entity", "listed_name": "Pacific Financial Group"})],
             names={"P1": "Some Customer Inc"},
             alerts={"P1": dict(search_fields="Name,Country", search_fields_value="Some Customer Inc,United States",
                                entity_name="Pacific Financial Group", best_name=None, full_name=None, listing=other,
                                file_date=None)})
    llm = FakeLLM(_j())
    r = _run(llm, h, _case(NEW_CUSTOMER))
    assert (r.disposition, r.rule_applied, llm.calls) == ("REVIEW", "no_whitelisted_pattern", [])


def test_similar_listing_reads_the_xml_listing_details():
    from app.pipeline_model_test_pattern import similar_listing
    a = ("Entity Name: Wealth-incomeearners Reference No.: Reason: Unauthorised - Firms, Individuals and Overseas Firms "
         "Notes:This firm is not authorised. Address Information  -----  Address Type: Current Street 1: 360 Main St "
         "City: Winnipeg State: MB Country: CANADA Postal Code: R3C 3Z3 AKA Listing NOT AVAILABLE")
    b = a.replace("Notes:This firm is not authorised.", "Notes:Updated warning text.")
    c = a.replace("Country: CANADA", "Country: PERU").replace("City: Winnipeg State: MB", "City: Lima State: LI")
    assert similar_listing(a, b)[0] and "reason" in similar_listing(a, b)[1]
    assert similar_listing(a, c) == (False, "countries differ")


def test_a_failed_ai_call_is_review(history):
    r = _run(FakeLLM(error=RuntimeError("down")), history, _case(NEW_CUSTOMER))
    assert (r.disposition, r.rule_applied) == ("REVIEW", "ai_error") and "down" in r.model_test["error"]


def test_at_most_eight_entries(tmp_path):
    h = HistoryStore(str(tmp_path / "h2.db"))
    for i in range(12):
        _seed(h, f"W{i:02}", f"Customer {i} Inc")
    llm = FakeLLM(_j("REVIEW", []))
    r = _run(llm, h, _case(NEW_CUSTOMER))
    assert len(r.similar_whitelisted) == MAX_ENTRIES == 8 and llm.calls[0]["user"].count("customer ") == 4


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
