"""Tests for /adjudicate/fastv3: risk policy, exact repeats, the score gate, the
single LLM call and the policy applied in Python. Fakes only: no real LLM, Ollama
or Chroma; a temporary SQLite history.
"""
import json
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_fastv3 import (
    GATE_AI_POLICY, GATE_BELOW_THRESHOLD, GATE_PRIOR_CONFIRMED, GATE_REPEAT_CLEARED,
    GATE_REPEAT_CONFIRMED, GATE_REPEAT_MIXED, adjudicate_fastv3,
)
from app.risk_sources import CONFIG_PATH, assess_risk, load_policy
from models.adjudication import CaseInput
from models.schemas import CaseRecord, RetrievedCase
from rag.history import HistoryStore, fingerprint_of_case, payload_fingerprint


# ---- fakes -----------------------------------------------------------------------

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


class FakeEmbedder:
    model = "fake"

    def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeStore:
    def __init__(self, cleared=()):
        self._cleared = list(cleared)
        self.embedder = FakeEmbedder()
        self.wheres = []

    def query_embedding(self, emb, k, where=None):
        self.wheres.append(where)
        return self._cleared[:k]


def _cleared(id_, text="Screened party: SOMEONE ELSE, 1 ST."):
    return RetrievedCase(id=id_, document=text, distance=0.3,
                         metadata={"verdict": "likely_not_match", "remarks": "DIFFERENT LOCATION"})


def _doc(party):
    return f"Screened party: {party}. Matched listed entity: X."


def _case(name="maya sharma", country="Canada", listed="Maya Sharma", listed_country="Canada",
          listing_extra="", id="T1"):
    listing = f"Listed Name: {listed}  Country: {listed_country}  {listing_extra}"
    return CaseInput(id=id, search_fields="Name, Country", search_fields_value=f"{name} | {country}",
                     xml_entity_name=listed, xml_listing=listing)


@pytest.fixture
def history(tmp_path):
    return HistoryStore(str(tmp_path / "h.db"))


def _run(case, history, llm=None, store=None):
    return adjudicate_fastv3(case, llm=llm or FakeLLM(), store=store or FakeStore(),
                             history=history, settings=Settings(_env_file=None))


def _same(same_situation_as=None, same=True, conf=0.9):
    return {"same_entity": same, "same_situation_as": same_situation_as, "confidence": conf,
            "reason": "r"}


# ---- risk policy ---------------------------------------------------------------------

def test_policy_file_loads_and_has_the_24_rated_sources():
    cfg = load_policy()
    assert len(cfg["sources"]) == 24
    assert {s["rating"] for s in cfg["sources"]} <= {"High", "Medium", "Low"}


@pytest.mark.parametrize("text, rating, source_id", [
    ("Position: Entity listed on the OFAC SDN list", "High", 1),
    ("Position: Member of the Health Professions Review Board", "Medium", 7),
    ("Position: Entity listed on the FinCEN US MSB list", "Low", 15),
    ("Notes: He was sentenced to five years for drug trafficking", "High", 17),
    ("Notes: Type of Facility: Medical", "Low", 16),
    ("Listed Name: Maya Sharma  Country: Nepal", "Low", 24),
])
def test_listing_wording_sets_the_rating(text, rating, source_id):
    a = assess_risk(text)
    assert a.rating == rating
    assert source_id in {s.id for s in a.sources}


def test_highest_rating_wins():
    a = assess_risk("Position: Mayor of Webb. Notes: convicted of fraud")   # PEP Medium + fraud High
    assert a.rating == "High"
    assert {5, 18} <= {s.id for s in a.sources}


def test_crime_story_mentioning_cannabis_is_not_a_licensed_business():
    a = assess_risk("police seized cannabis and cash; charged with drug trafficking")
    assert 16 not in {s.id for s in a.sources} and a.rating == "High"


def test_history_tags_count_only_on_confirmed_cases():
    confirmed = RetrievedCase(id="1", document="", distance=0, metadata={"verdict": "likely_match", "tags": "pep"})
    cleared = RetrievedCase(id="2", document="", distance=0, metadata={"verdict": "likely_not_match", "tags": "adverse media"})
    a = assess_risk("Listed Name: X", [confirmed, cleared])
    assert a.rating == "Medium"                                   # pep from the confirmed case only
    assert any(s.id == "tag:pep" and "case 1" in s.evidence for s in a.sources)
    assert not any(s.id == "tag:adverse media" for s in a.sources)


def test_bad_rating_in_the_policy_file_is_rejected(tmp_path):
    cfg = json.load(open(CONFIG_PATH, encoding="utf-8"))
    cfg["sources"][0]["rating"] = "Hgih"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(str(p))


# ---- exact repeat ------------------------------------------------------------------------

def test_fingerprint_ignores_spacing_and_case_but_not_words():
    a = payload_fingerprint("Name", "MAYA  SHARMA", "Maya Sharma", None, None, "Notes: x")
    assert a == payload_fingerprint("name", "maya sharma", "MAYA SHARMA", "", "", "notes:   x")
    assert a != payload_fingerprint("Name", "MAYA SHARMA", "Maya Sharma", None, None, "Notes: y")


def _seed_repeat(history, case, *verdicts):
    history.upsert([CaseRecord(id=f"R{i}", document=_doc("MAYA SHARMA, CANADA"),
                               metadata={"verdict": v, "remarks": "DIFFERENT LOCATION"})
                    for i, v in enumerate(verdicts)],
                   fingerprints={f"R{i}": fingerprint_of_case(case) for i in range(len(verdicts))})


def test_repeat_always_cleared_clears_without_the_llm(history):
    case = _case()
    _seed_repeat(history, case, "likely_not_match", "likely_not_match")
    llm = FakeLLM()
    res = _run(case, history, llm)
    assert res.disposition == "CLEAR" and res.confidence == 0.99
    assert res.gate == GATE_REPEAT_CLEARED and res.llm_called is False and llm.calls == 0
    assert res.cited_case_ids == ["R0", "R1"] and "DIFFERENT LOCATION" in res.rationale


def test_repeat_confirmed_is_review(history):
    case = _case()
    _seed_repeat(history, case, "likely_match")
    res = _run(case, history)
    assert (res.disposition, res.gate, res.confidence) == ("REVIEW", GATE_REPEAT_CONFIRMED, 0.0)


def test_repeat_with_conflicting_verdicts_is_review(history):
    case = _case()
    _seed_repeat(history, case, "likely_match", "likely_not_match")
    res = _run(case, history)
    assert (res.disposition, res.gate) == ("REVIEW", GATE_REPEAT_MIXED)


def test_repeat_unclear_continues_to_the_normal_steps(history):
    case = _case(listed_country="Nepal")                             # scores 0.75
    _seed_repeat(history, case, "unclear")
    res = _run(case, history)
    assert res.gate == GATE_BELOW_THRESHOLD


def test_a_one_word_difference_is_not_a_repeat(history):
    case = _case(listed_country="Nepal")
    _seed_repeat(history, case, "likely_not_match")
    changed = _case(listed_country="Nepal", listing_extra="Notes: new")
    assert _run(changed, history).gate == GATE_BELOW_THRESHOLD


# ---- score gate -----------------------------------------------------------------------

def test_below_threshold_clears_without_the_llm(history):
    res = _run(_case(listed_country="Nepal"), history)
    assert res.disposition == "CLEAR" and res.gate == GATE_BELOW_THRESHOLD and res.llm_called is False


def test_below_threshold_with_prior_confirmed_is_review(history):
    history.upsert([CaseRecord(id="P1", document=_doc("MAYA SHARMA, CANADA"),
                               metadata={"verdict": "likely_match"})], names={"P1": "MAYA SHARMA"})
    res = _run(_case(listed_country="Nepal"), history)
    assert (res.disposition, res.gate, res.confidence) == ("REVIEW", GATE_PRIOR_CONFIRMED, 0.0)


# ---- the single LLM call and the policy ------------------------------------------------

def test_one_call_thinking_off_cleared_precedents_only(history):
    llm, store = FakeLLM(_same()), FakeStore([_cleared("C1")])
    res = _run(_case(), history, llm, store)
    assert llm.calls == 1 and llm.think == [False]
    assert store.wheres == [{"verdict": "likely_not_match"}]
    assert res.llm_called is True and res.gate == GATE_AI_POLICY


def test_prompt_has_the_rating_and_no_country_risk_line(history):
    llm = FakeLLM(_same())
    _run(_case(country="Iran", listed_country="Iran"), history, llm, FakeStore([_cleared("C1")]))
    p = llm.prompts[0]
    assert "RISK RATING (firm policy - fixed)" in p and "Rating: Low" in p
    assert "country_risk" not in p and "high-risk third country" not in p
    assert "[case_id=C1]" in p


@pytest.mark.parametrize("extra, disp, rule", [
    ("Position: Entity listed on the OFAC SDN list", "FLAG", "policy_high_flag"),
    ("Position: Member of the Board of Health", "REVIEW", "policy_medium_review"),
])
def test_same_entity_high_flags_and_medium_reviews(history, extra, disp, rule):
    res = _run(_case(listing_extra=extra), history, FakeLLM(_same()), FakeStore([_cleared("C1")]))
    assert (res.disposition, res.rule_applied) == (disp, rule)
    assert res.risk is not None and res.match_quality.is_match is True


def test_low_clears_only_with_a_cleared_case_that_was_shown(history):
    res = _run(_case(), history, FakeLLM(_same("C1")), FakeStore([_cleared("C1")]))
    assert (res.disposition, res.rule_applied, res.cited_case_ids) == ("CLEAR", "low_same_situation_as_cleared", ["C1"])


def test_low_with_an_invented_case_id_is_review(history):
    res = _run(_case(), history, FakeLLM(_same("NOT-SHOWN")), FakeStore([_cleared("C1")]))
    assert res.disposition == "REVIEW" and res.rule_applied == "low_no_matching_clearance"
    assert "NOT-SHOWN" in res.rationale


def test_low_without_any_matching_clearance_is_review(history):
    res = _run(_case(), history, FakeLLM(_same(None)), FakeStore([_cleared("C1")]))
    assert res.disposition == "REVIEW"


def test_not_same_entity_clears_at_any_rating(history):
    res = _run(_case(listing_extra="Position: Entity listed on the OFAC SDN list"), history,
               FakeLLM(_same(same=False)), FakeStore())
    assert (res.disposition, res.rule_applied) == ("CLEAR", "ai_not_same_entity")


def test_not_same_entity_but_confirmed_before_is_review(history):
    history.upsert([CaseRecord(id="P1", document=_doc("MAYA SHARMA, CANADA"),
                               metadata={"verdict": "likely_match"})], names={"P1": "MAYA SHARMA"})
    res = _run(_case(), history, FakeLLM(_same(same=False)), FakeStore())
    assert (res.disposition, res.rule_applied) == ("REVIEW", "ai_not_same_but_prior_confirmed")


def test_low_but_confirmed_before_is_review_and_uses_the_pep_tag(history):
    history.upsert([CaseRecord(id="P1", document=_doc("MAYA SHARMA, CANADA"),
                               metadata={"verdict": "likely_match", "tags": "pep"})], names={"P1": "MAYA SHARMA"})
    res = _run(_case(), history, FakeLLM(_same("C1")), FakeStore([_cleared("C1")]))
    assert res.risk_rating == "Medium"                              # pep tag on the confirmed case
    assert (res.disposition, res.rule_applied) == ("REVIEW", "policy_medium_review")


def test_llm_failure_is_review(history):
    res = _run(_case(), history, FakeLLM(RuntimeError("boom")), FakeStore())
    assert (res.disposition, res.rule_applied) == ("REVIEW", "ai_error")


# ---- API --------------------------------------------------------------------------------

@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv3_endpoint_returns_the_new_fields(history):
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(), FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, Country", "search_fields_value": "maya sharma | Canada",
                "xml_entity_name": "Maya Sharma", "xml_listing": "Listed Name: Maya Sharma  Country: Nepal  "}
        j = TestClient(app).post("/adjudicate/fastv3", json=body).json()
        assert j["disposition"] == "CLEAR" and j["llm_called"] is False
        assert j["gate"] == GATE_BELOW_THRESHOLD and j["risk_rating"] == "Low"
        assert j["rule_applied"] == "score_below_threshold" and j["risk_sources"]
    finally:
        app.dependency_overrides.clear()
