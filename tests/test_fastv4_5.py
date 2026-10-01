"""Tests for /adjudicate/fastv4.5: step 5 finds past whitelisted alerts only through the
LexisNexis side (similar listed name) or the meaning search - never our customer's name;
up to 20 cases. Fakes only; a temporary SQLite history."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_fastv4_5 import adjudicate_fastv4_5
from models.adjudication import CaseInput
from models.schemas import CaseRecord, RetrievedCase
from rag.history import HistoryStore, fingerprint_of_case


class FakeLLM:
    def __init__(self, *outputs):
        self._outputs, self.calls, self.prompts = list(outputs), 0, []

    def chat_json(self, system, user, schema, think=None, num_ctx=None):
        self.num_ctx = num_ctx
        if self.calls >= len(self._outputs):
            raise AssertionError("LLM called but no output queued")
        self.prompts.append(user)
        out = self._outputs[self.calls]
        self.calls += 1
        return schema.model_validate(out)


class FakeStore:
    class _E:
        model = "fake"

        def embed(self, texts):
            return [[0.1] for _ in texts]

    embedder = _E()

    def __init__(self, hits=()):
        self.hits, self.ks = list(hits), []

    def query_embedding(self, emb, k, where=None):
        self.ks.append(k)
        return self.hits[:k]


LISTING = "Listed Name: Maya Sharma  Country: Nepal  City: Kathmandu  "


def _case():
    return CaseInput(id="NEW", search_fields="Name, City, Country", search_fields_value="Maya Sharma | Pokhara | Nepal",
                     xml_entity_name="Maya Sharma", xml_listing=LISTING)


def _seed(history, cid, name="MAYA SHARMA", listed="Maya Sharma", verdict="likely_not_match", fp=None):
    history.upsert([CaseRecord(id=cid, document=f"Screened party: {name}, NEPAL.",
                               metadata={"verdict": verdict, "remarks": "NOT A MATCH, DIFFERENT LOCATION",
                                         "tags": "", "listed_name": listed})],
                   names={cid: name}, fingerprints={cid: fp} if fp else None,
                   alerts={cid: dict(search_fields="Name,Country", search_fields_value=f"{name},NEPAL",
                                     entity_name=listed, best_name=None, full_name=None, listing=LISTING,
                                     file_date="1/5/2026 8:35:04 PM")})


@pytest.fixture
def history(tmp_path):
    return HistoryStore(str(tmp_path / "h.db"))


def _run(history, llm, store=None, case=None):
    return adjudicate_fastv4_5(case or _case(), llm=llm, store=store or FakeStore(), history=history,
                               settings=Settings(_env_file=None))


def _j(decision="CLEAR", cited=()):
    return {"decision": decision, "cited_cases": list(cited), "confidence": 0.8, "reasoning": "r"}


def test_our_customer_name_alone_does_not_find_a_case(history):
    _seed(history, "C1", listed="Totally Different Bank Ltd")      # same customer, other listing
    res = _run(history, FakeLLM())
    assert res.rule_applied == "no_similar_whitelisted"


def test_similar_listed_name_finds_a_case(history):
    _seed(history, "L1", name="JOHN OTHER")                         # other customer, same listing name
    res = _run(history, FakeLLM(_j("CLEAR", ["L1"])))
    assert res.disposition == "CLEAR" and res.similar_whitelisted[0]["matched_on"] == "listed name"


def test_meaning_search_alone_finds_a_case(history):
    _seed(history, "V1", name="JOHN OTHER", listed="Other Bank")    # neither name similar
    hit = RetrievedCase(id="V1", document="x", distance=0.2, metadata={"verdict": "likely_not_match"})
    store = FakeStore([hit])
    res = _run(history, FakeLLM(_j("FLAG", ["V1"])), store)
    assert res.similar_whitelisted[0]["matched_on"] == "meaning search" and store.ks == [20]


def test_listed_matches_come_before_meaning_results_and_at_most_twenty(history):
    for i in range(25):
        _seed(history, f"V{i:02}", name="JOHN OTHER", listed="Other Bank")
    _seed(history, "L1", name="JOHN OTHER")
    hits = [RetrievedCase(id=f"V{i:02}", document="x", distance=0.2, metadata={"verdict": "likely_not_match"})
            for i in range(25)]
    res = _run(history, FakeLLM(_j("FLAG", ["L1"])), FakeStore(hits))
    ids = [c["case_id"] for c in res.similar_whitelisted]
    assert len(ids) == 20 and ids[0] == "L1"


def test_confirmed_cases_are_not_used(history):
    _seed(history, "M1", name="JOHN OTHER", verdict="likely_match")
    assert _run(history, FakeLLM()).rule_applied == "no_similar_whitelisted"


def test_exact_repeat_and_score_gate_unchanged(history):
    c = _case()
    _seed(history, "W1", fp=fingerprint_of_case(c))
    assert _run(history, FakeLLM(), case=c).rule_applied == "exact_repeat_whitelisted"
    low = CaseInput(id="LOW", search_fields="Name, Country", search_fields_value="Maya Sharma | Canada",
                    xml_entity_name="Maya Sharma", xml_listing=LISTING)
    assert _run(history, FakeLLM(), case=low).rule_applied == "score_below_threshold"


def test_clear_needs_a_valid_citation(history):
    _seed(history, "L1", name="JOHN OTHER")
    assert _run(history, FakeLLM(_j("CLEAR", ["NOPE"]))).rule_applied == "clear_without_valid_citation"


@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


def test_fastv4_5_endpoint(history):
    _seed(history, "L1", name="JOHN OTHER")
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(_j("CLEAR", ["L1"])),
                                                       FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, City, Country", "search_fields_value": "Maya Sharma | Pokhara | Nepal",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post("/adjudicate/fastv4.5", json=body).json()
        assert j["disposition"] == "CLEAR" and j["similar_whitelisted"][0]["matched_on"] == "listed name"
    finally:
        app.dependency_overrides.clear()


def test_v45_uses_the_larger_context_window(history):
    _seed(history, "L1", name="JOHN OTHER")
    llm = FakeLLM(_j("CLEAR", ["L1"]))
    _run(history, llm)
    assert llm.num_ctx == 12288


def test_clear_on_a_reason_that_fails_becomes_flag(history):
    _seed(history, "L1", name="JOHN OTHER")
    c = CaseInput(id="NEW", search_fields="Name, City, Country", search_fields_value="Maya Sharma | Kathmandu | Nepal",
                  xml_entity_name="Maya Sharma", xml_listing=LISTING)
    res = _run(history, FakeLLM(_j("CLEAR", ["L1"])), case=c)
    assert (res.disposition, res.rule_applied) == ("FLAG", "clear_reason_does_not_hold")
