"""Tests for /adjudicate/fastv4.4 (fastv4.3 with OR similarity): exact repeat of a whitelisted alert, the score
gate, similar whitelisted alerts (both names >= 0.80), the single AI call and the
CLEAR-needs-a-citation guard. Fakes only; a temporary SQLite history."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_fastv4_4 import adjudicate_fastv4_4
from models.adjudication import CaseInput
from models.schemas import CaseRecord, RetrievedCase
from rag.history import HistoryStore, fingerprint_of_case


class FakeLLM:
    def __init__(self, *outputs):
        self._outputs, self.calls, self.think, self.prompts = list(outputs), 0, [], []

    def chat_json(self, system, user, schema, think=None):
        if self.calls >= len(self._outputs):
            raise AssertionError("LLM called but no output queued")
        self.think.append(think)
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


def _case(value="Maya Sharma | Pokhara | Nepal", listed="Maya Sharma", listing=LISTING):
    return CaseInput(id="NEW", search_fields="Name, City, Country", search_fields_value=value,
                     xml_entity_name=listed, xml_listing=listing)


def _seed(history, cid, verdict="likely_not_match", name="MAYA SHARMA", listed="Maya Sharma",
          listing=LISTING, remarks="SAME NAME, NOT A MATCH, DIFFERENT LOCATION", fingerprint=None):
    history.upsert([CaseRecord(id=cid, document=f"Screened party: {name}, NEPAL.",
                               metadata={"verdict": verdict, "remarks": remarks, "tags": "", "listed_name": listed})],
                   names={cid: name}, fingerprints={cid: fingerprint} if fingerprint else None,
                   alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{name},NEPAL",
                                     entity_name=listed, best_name=None, full_name=None, listing=listing,
                                     file_date="1/5/2026 8:35:04 PM")})


@pytest.fixture
def history(tmp_path):
    return HistoryStore(str(tmp_path / "h.db"))


def _run(case, history, llm, store=None):
    return adjudicate_fastv4_4(case, llm=llm, store=store or FakeStore(), history=history,
                               settings=Settings(_env_file=None))


def _j(decision, cited=(), conf=0.8):
    return {"decision": decision, "cited_cases": list(cited), "confidence": conf, "reasoning": "r"}


def test_exact_repeat_of_a_whitelisted_alert_clears_and_stops(history):
    c = _case()
    _seed(history, "W1", fingerprint=fingerprint_of_case(c))
    llm = FakeLLM()
    res = _run(c, history, llm)
    assert (res.disposition, res.rule_applied, res.confidence) == ("CLEAR", "exact_repeat_whitelisted", 0.99)
    assert llm.calls == 0 and "Exact match to previously whitelisted alert" in res.rationale


def test_exact_repeat_of_a_confirmed_alert_is_not_a_whitelist_hit(history):
    c = _case()
    _seed(history, "M1", verdict="likely_match", fingerprint=fingerprint_of_case(c))
    res = _run(c, history, FakeLLM())
    assert res.rule_applied != "exact_repeat_whitelisted"


def test_score_below_080_clears_and_stops(history):
    _seed(history, "W1")
    res = _run(_case(value="Maya Sharma | Toronto | Canada"), history, FakeLLM())
    assert (res.disposition, res.rule_applied, res.llm_called) == ("CLEAR", "score_below_threshold", False)


def test_no_similar_whitelisted_alert_is_review_without_ai(history):
    _seed(history, "W1", name="JOHN OTHER", listed="Someone Else")
    llm = FakeLLM()
    res = _run(_case(), history, llm)
    assert (res.disposition, res.rule_applied) == ("REVIEW", "no_similar_whitelisted") and llm.calls == 0


def test_confirmed_past_cases_are_not_used(history):
    _seed(history, "M1", verdict="likely_match")
    res = _run(_case(), history, FakeLLM())
    assert res.rule_applied == "no_similar_whitelisted"


def test_either_name_is_enough(history):
    _seed(history, "W1", listed="Totally Different Bank Ltd")         # customer similar, listing not
    res = _run(_case(), history, FakeLLM(_j("FLAG", ["W1"])))
    assert res.similar_whitelisted[0]["matched_on"] == "screened name"


def test_listed_name_alone_is_enough(history):
    _seed(history, "W2", name="JOHN OTHER")                            # listing similar, customer not
    res = _run(_case(), history, FakeLLM(_j("CLEAR", ["W2"])))
    assert (res.disposition, res.similar_whitelisted[0]["matched_on"]) == ("CLEAR", "listed name")


def test_neither_name_similar_is_review(history):
    _seed(history, "W1", name="JOHN OTHER", listed="Totally Different Bank Ltd")
    assert _run(_case(), history, FakeLLM()).rule_applied == "no_similar_whitelisted"


def test_both_names_first_and_at_most_ten(history):
    for i in range(12):
        _seed(history, f"L{i:02}", name="JOHN OTHER")                   # listed name only
    _seed(history, "B1")                                                # both names
    res = _run(_case(), history, FakeLLM(_j("FLAG", ["B1"])))
    ids = [c["case_id"] for c in res.similar_whitelisted]
    assert len(ids) == 10 and ids[0] == "B1"


def test_similar_whitelisted_goes_to_one_ai_call_without_thinking(history):
    _seed(history, "W1")
    llm = FakeLLM(_j("CLEAR", ["W1"]))
    res = _run(_case(), history, llm)
    assert (res.disposition, res.rule_applied) == ("CLEAR", "similar_pattern_whitelistable")
    assert llm.think == [False] and res.cited_case_ids == ["W1"]
    assert res.similar_whitelisted[0]["case_id"] == "W1" and res.ai_reasoning == "r"
    assert "should we clear THIS hit" not in llm.prompts[0] and "[case_id=W1] WHITELISTED" in llm.prompts[0]


def test_vector_candidates_need_at_least_one_similar_name(history):
    _seed(history, "V1", name="MAYA SHARMA")
    _seed(history, "V2", name="JOHN OTHER", listed="Other Bank")
    hits = [RetrievedCase(id=i, document="x", distance=0.2, metadata={"verdict": "likely_not_match"}) for i in ("V1", "V2")]
    store = FakeStore(hits)
    res = _run(_case(), history, FakeLLM(_j("FLAG", ["V1"])), store)
    assert [c["case_id"] for c in res.similar_whitelisted] == ["V1"]
    assert store.wheres == [{"verdict": "likely_not_match"}]


@pytest.mark.parametrize("decision, rule", [("FLAG", "similar_pattern_not_sure"), ("REVIEW", "no_comparable_pattern")])
def test_flag_and_review_pass_through(history, decision, rule):
    _seed(history, "W1")
    res = _run(_case(), history, FakeLLM(_j(decision, ["W1"])))
    assert (res.disposition, res.rule_applied) == (decision, rule)


def test_clear_without_a_valid_citation_becomes_flag(history):
    _seed(history, "W1")
    res = _run(_case(), history, FakeLLM(_j("CLEAR", ["NOT-SHOWN"])))
    assert (res.disposition, res.rule_applied) == ("FLAG", "clear_without_valid_citation")


def test_ai_failure_with_similar_cases_is_flag(history):
    _seed(history, "W1")
    res = _run(_case(), history, FakeLLM(RuntimeError("x")))
    assert (res.disposition, res.rule_applied) == ("FLAG", "ai_error")


@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv4_4_endpoint(history):
    _seed(history, "W1")
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(_j("CLEAR", ["W1"])),
                                                       FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, City, Country", "search_fields_value": "Maya Sharma | Pokhara | Nepal",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post("/adjudicate/fastv4.4", json=body).json()
        assert j["disposition"] == "CLEAR" and j["similar_whitelisted"] and j["python_reasoning"]
    finally:
        app.dependency_overrides.clear()


def test_clear_on_a_reason_that_fails_becomes_flag(history):
    _seed(history, "W1")
    res = _run(_case(value="Maya Sharma | Kathmandu | Nepal"), history, FakeLLM(_j("CLEAR", ["W1"])))
    assert (res.disposition, res.rule_applied) == ("FLAG", "clear_reason_does_not_hold")
