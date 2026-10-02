"""Model-test endpoints: fastv4.4 with the AI call made by a chosen model, thinking on.
Fakes only; a temporary SQLite history."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.pipeline_model_test import MODEL_TESTS, NUM_CTX, TIMEOUT_S, adjudicate_model_test
from models.adjudication import CaseInput
from models.schemas import CaseRecord
from rag.history import HistoryStore

LISTING = "Listed Name: Maya Sharma  Country: Nepal  City: Kathmandu  "


class FakeLLM:
    def __init__(self, out=None, error=None):
        self.out, self.error, self.calls = out, error, []

    def chat_json_traced(self, system, user, schema, model=None, think=None, num_ctx=None, timeout=None):
        self.calls.append(dict(model=model, think=think, num_ctx=num_ctx, timeout=timeout))
        self.systems = getattr(self, "systems", []) + [system]
        self.users = getattr(self, "users", []) + [user]
        if self.error:
            raise self.error
        return schema.model_validate(self.out), dict(
            model=model, load_s=2.0, prompt_tokens=3000, prompt_s=1.0, output_tokens=600, output_s=12.0,
            total_s=15.0, thinking="let me think", attempts=1)

    def chat_json(self, *a, **k):
        raise AssertionError("the model under test must be called through chat_json_traced")


class FakeStore:
    class _E:
        model = "fake"

        def embed(self, texts):
            return [[0.1] for _ in texts]

    embedder = _E()

    def query_embedding(self, emb, k, where=None):
        return []


@pytest.fixture
def history(tmp_path):
    h = HistoryStore(str(tmp_path / "h.db"))
    h.upsert([CaseRecord(id="W1", document="Screened party: MAYA SHARMA, NEPAL.",
                         metadata={"verdict": "likely_not_match", "remarks": "NOT A MATCH, DIFFERENT LOCATION",
                                   "listed_name": "Maya Sharma"})],
             names={"W1": "MAYA SHARMA"},
             alerts={"W1": dict(search_fields="Name,Country", search_fields_value="MAYA SHARMA,NEPAL",
                                entity_name="Maya Sharma", best_name=None, full_name=None, listing=LISTING,
                                file_date=None)})
    return h


def _case(value="Maya Sharma | Kathmandu | Nepal"):
    return CaseInput(id="NEW", search_fields="Name, City, Country", search_fields_value=value,
                     xml_entity_name="Maya Sharma", xml_listing=LISTING)


def _j(decision="CLEAR"):
    return {"decision": decision, "cited_cases": ["W1"], "confidence": 0.9, "reasoning": "r"}


@pytest.mark.parametrize("key", list(MODEL_TESTS))
def test_each_model_is_called_with_thinking_on_and_the_large_window(history, key):
    llm = FakeLLM(_j())
    r = adjudicate_model_test(key, _case(), llm=llm, store=FakeStore(), history=history,
                              settings=Settings(_env_file=None))
    assert llm.calls == [dict(model=MODEL_TESTS[key]["model"], think=MODEL_TESTS[key]["think"], num_ctx=NUM_CTX,
                              timeout=TIMEOUT_S)]
    assert r.model_test["prompt"] == ("modified" if MODEL_TESTS[key].get("system") else "fastv4.4")
    assert r.model_test["model"] == MODEL_TESTS[key]["model"]


def test_gpt_oss_is_tested_at_medium_and_high_thinking():
    assert MODEL_TESTS["gpt-oss-20b"]["think"] == "medium"
    assert MODEL_TESTS["gpt-oss-20b-high"] == dict(model="gpt-oss:20b", think="high",
                                                   label="gpt-oss 20B (high thinking)")


def test_the_ai_decision_is_reported_before_python_overrides_it(history):
    # the location now matches, so the analyst's "different location" no longer holds
    r = adjudicate_model_test("deepseek-r1-8b", _case(), llm=FakeLLM(_j("CLEAR")), store=FakeStore(),
                              history=history, settings=Settings(_env_file=None))
    t = r.model_test
    assert (t["ai_decision"], r.disposition, t["python_overrode"]) == ("CLEAR", "FLAG", True)


def test_timings_leave_out_the_load_time(history):
    r = adjudicate_model_test("gpt-oss-20b", _case(), llm=FakeLLM(_j("FLAG")), store=FakeStore(),
                              history=history, settings=Settings(_env_file=None))
    t = r.model_test
    assert (t["seconds_without_load"], t["writing_s"], t["thinking"], t["thinking_words"]) ==         (13.0, 12.0, "let me think", 3)
    assert t["python_overrode"] is False


def test_a_failed_model_call_is_reported(history):
    r = adjudicate_model_test("qwen3-4b-thinking", _case(), llm=FakeLLM(error=RuntimeError("boom")),
                              store=FakeStore(), history=history, settings=Settings(_env_file=None))
    assert r.rule_applied == "ai_error" and "boom" in r.model_test["error"] and r.model_test["ai_called"]


def test_no_ai_call_below_the_score_gate(history):
    llm = FakeLLM(_j())
    r = adjudicate_model_test("gpt-oss-20b", _case("Maya Sharma | Toronto | Canada"), llm=llm,
                              store=FakeStore(), history=history, settings=Settings(_env_file=None))
    assert llm.calls == [] and r.model_test["ai_called"] is False


@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


@pytest.mark.parametrize("key", list(MODEL_TESTS))
def test_one_endpoint_per_model(history, key):
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(_j("FLAG")),
                                                       FakeStore(), history)
    try:
        body = {"id": "A1", "search_fields": "Name, City, Country",
                "search_fields_value": "Maya Sharma | Kathmandu | Nepal",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post(f"/adjudicate/modeltest/{key}", json=body).json()
        assert j["model_test"]["label"] == MODEL_TESTS[key]["label"] and j["disposition"] == "FLAG"
    finally:
        app.dependency_overrides.clear()


def test_qwen3_30b_a3b_thinking_is_a_model_test():
    assert MODEL_TESTS["qwen3-30b-a3b-thinking"] == dict(model="qwen3:30b-a3b-thinking-2507-q4_K_M", think=True,
                                                         label="Qwen3 30B-A3B Thinking (2507)")


def test_the_modified_prompt_changes_only_the_instructions(history):
    from app.prompts_model_test import MODIFIED_SYSTEM
    from app.prompts_v4_4 import SYSTEM as V44_SYSTEM
    plain, modified = FakeLLM(_j()), FakeLLM(_j())
    for key, llm in (("gpt-oss-20b", plain), ("modified-prompt-gpt-oss-20b", modified)):
        adjudicate_model_test(key, _case(), llm=llm, store=FakeStore(), history=history,
                              settings=Settings(_env_file=None))
    assert plain.systems == [V44_SYSTEM] and modified.systems == [MODIFIED_SYSTEM]
    assert plain.users == modified.users                          # same alert, facts and cases
    assert MODEL_TESTS["modified-prompt-gpt-oss-20b"]["model"] == MODEL_TESTS["gpt-oss-20b"]["model"]
    assert MODEL_TESTS["modified-prompt-gpt-oss-20b"]["think"] == MODEL_TESTS["gpt-oss-20b"]["think"]


def test_the_current_model_is_tested_on_both_prompts():
    from app.prompts_model_test import MODIFIED_SYSTEM
    assert MODEL_TESTS["qwen3-8b"] == dict(model="qwen3:8b", think=True,
                                           label="Qwen3 8B (current model, thinking on)")
    m = MODEL_TESTS["modified-prompt-qwen3-8b"]
    assert (m["model"], m["think"], m["system"]) == ("qwen3:8b", True, MODIFIED_SYSTEM)
