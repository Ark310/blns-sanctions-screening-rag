from models.adjudication import CaseInput, PromptOverrides, AdjudicationResult
from models.schemas import RetrievedCase
from app.pipeline_hybrid import adjudicate_hybrid
from app.config import Settings


class FakeLLM:
    def __init__(self, outputs):
        self._o = list(outputs); self.calls = 0; self.systems = []
    def chat_json(self, system, user, schema):
        self.systems.append(system)
        out = self._o[self.calls]; self.calls += 1
        return schema.model_validate(out)


class FakeStore:
    def __init__(self, r): self._r = r; self.query_calls = 0
    def query(self, text, k, where=None): self.query_calls += 1; return self._r


def _s(): return Settings(_env_file=None)
def _case(): return CaseInput(id="H1", search_fields_value="ACME CORP,COSTA RICA",
                              xml_entity_name="Acme S.A.", xml_score=98.0,
                              xml_listing="Name: Acme S.A.  Reason: tax evasion.  Country: Costa Rica  ")
def _risk(cat="Adverse Media", lvl="Medium"): return {"category": cat, "level": lvl, "rationale": "r"}


def test_hybrid_full_path_populates_risk_and_blocking_trace():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        _risk(),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same"},
        {"disposition": "CLEAR", "confidence": 0.8, "cited_case_ids": ["11"], "rationale": "cleared"},
    ])
    res = adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert isinstance(res, AdjudicationResult)
    assert res.disposition == "CLEAR" and res.risk is not None
    assert any("blocking" in t.lower() for t in res.trace)      # blocking recorded
    assert llm.calls == 4


def test_hybrid_applies_prompt_override():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    overrides = PromptOverrides(match_quality="CUSTOM MATCH RULES XYZ")
    res = adjudicate_hybrid(_case(), overrides, llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "CLEAR"
    assert "CUSTOM MATCH RULES XYZ" in llm.systems[0]            # override reached the LLM
    assert '"is_match"' in llm.systems[0]                        # contract still appended


def test_hybrid_non_match_skips_risk():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "diff entity"}])
    res = adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "CLEAR" and res.risk is None and llm.calls == 1


def test_hybrid_low_match_forces_review_even_if_llm_says_flag():
    # Safety cap: a weak (Low) genuine match must be REVIEW even if the disposition
    # LLM returns FLAG — the code overrides it.
    llm = FakeLLM([
        {"level": "Low", "is_match": True, "rationale": "weak but same entity"},
        _risk("Sanctions/BIS/Terrorism", "High"),
        {"disposition": "FLAG", "confidence": 0.9, "cited_case_ids": [], "rationale": "model wanted FLAG"},
    ])
    res = adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "REVIEW"          # forced, not fd.disposition
    assert res.risk is not None
    assert llm.calls == 3                        # match + risk + no-precedent disposition (no RAG)


def test_hybrid_no_precedent_forces_review_even_if_llm_says_flag():
    # Safety cap: genuine High match with no comparable precedent must be REVIEW
    # even if the disposition LLM returns FLAG.
    retrieved = [RetrievedCase(id="9", document="unrelated", distance=0.9, metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        _risk("Sanctions/BIS/Terrorism", "High"),
        {"similar_case_ids": [], "are_any_similar": False, "rationale": "no precedent"},
        {"disposition": "FLAG", "confidence": 0.95, "cited_case_ids": [], "rationale": "model wanted FLAG"},
    ])
    res = adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.disposition == "REVIEW"          # forced, not fd.disposition
    assert res.risk is not None and res.cited_case_ids == []
    assert llm.calls == 4


import json as _json


def _settings_with_config(tmp_path, cfg: dict):
    p = tmp_path / "hp.json"
    p.write_text(_json.dumps(cfg), encoding="utf-8")
    return Settings(_env_file=None, hybrid_prompts_file=str(p))


def test_config_file_default_used_when_no_override(tmp_path):
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    settings = _settings_with_config(tmp_path, {"match_quality": "CONFIG MATCH RULES ABC"})
    adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=settings)
    assert "CONFIG MATCH RULES ABC" in llm.systems[0]     # config-file instruction reached the LLM
    assert '"is_match"' in llm.systems[0]                  # contract still appended


def test_request_override_beats_config_file(tmp_path):
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    settings = _settings_with_config(tmp_path, {"match_quality": "CONFIG RULES"})
    overrides = PromptOverrides(match_quality="REQUEST RULES WIN")
    adjudicate_hybrid(_case(), overrides, llm=llm, store=FakeStore([]), settings=settings)
    assert "REQUEST RULES WIN" in llm.systems[0]
    assert "CONFIG RULES" not in llm.systems[0]


def test_no_config_file_uses_code_default(tmp_path):
    # points at a non-existent file -> {} -> code DEFAULT_MATCH is used
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    settings = Settings(_env_file=None, hybrid_prompts_file=str(tmp_path / "nope.json"))
    adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=settings)
    assert "same real-world entity" in llm.systems[0]      # phrase from DEFAULT_MATCH
