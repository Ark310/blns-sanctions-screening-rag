from models.adjudication import CaseInput, AdjudicationResult
from models.schemas import RetrievedCase
from app.pipeline import parse_case, adjudicate
from app.config import Settings


def test_parse_case_builds_query_text_and_fields():
    case = CaseInput(
        search_fields="Beneficiary Name,Beneficiary Country",
        search_fields_value="ACME CORP,COSTA RICA",
        xml_entity_name="Acme Trabajo S.A.",
        xml_best_name="Acme Trabajo S.A.",
        xml_full_name="Acme Trabajo S.A.",
        xml_score=98.0,
        xml_listing="Entity   Name: Acme Trabajo S.A.   Reference No.:4200101   "
                    "Notes:tax evasion case.   Country: Costa Rica   ",
    )
    parsed = parse_case(case)
    assert parsed.search["raw"] == "ACME CORP, COSTA RICA"
    assert "Acme Trabajo S.A." in parsed.matched_names
    assert parsed.listing["listed_name"] == "Acme Trabajo S.A."
    assert "ACME CORP" in parsed.query_text and "tax evasion" in parsed.query_text.lower()
    assert parsed.xml_score == 98.0


def test_parse_case_handles_empty():
    parsed = parse_case(CaseInput())
    assert parsed.search["raw"] == ""
    assert parsed.matched_names == []
    assert parsed.query_text == ""


class FakeLLM:
    """Returns a queued pydantic-validated object per chat_json call, ignoring prompts."""
    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.calls = 0
    def chat_json(self, system, user, schema):
        payload = self._outputs[self.calls]
        self.calls += 1
        return schema.model_validate(payload)


class FakeStore:
    def __init__(self, retrieved):
        self._retrieved = retrieved
        self.query_calls = 0
    def query(self, text, k, where=None):
        self.query_calls += 1
        return self._retrieved


def _settings():
    return Settings(_env_file=None)


def _case():
    return CaseInput(id="X1", search_fields_value="ACME CORP,COSTA RICA",
                     xml_entity_name="Acme S.A.", xml_score=98.0,
                     xml_listing="Name: Acme S.A.   Notes:tax evasion.   Country: Costa Rica   ")


def _risk(cat="Adverse Media", level="Medium"):
    return {"category": cat, "level": level, "rationale": "risk reason"}


_NON_MATCH = {"level": "Low", "is_match": False, "rationale": "company vs individual"}


def test_short_circuit_clear_when_not_a_match():
    llm = FakeLLM([_NON_MATCH,
                   {"confidence": 0.72, "rationale": "clearly different entities"}])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "CLEAR"
    assert res.risk is None
    assert store.query_calls == 0
    assert llm.calls == 2          # match-quality, then a non-match confidence call


def test_clear_confidence_comes_from_the_model_not_a_constant():
    """The 0.9 constant reported the same number for a well-evidenced clear and a
    guess. The model now states how sure it is that this is NOT the same entity."""
    llm = FakeLLM([_NON_MATCH,
                   {"confidence": 0.55, "rationale": "only the name was comparable"}])
    res = adjudicate(_case(), llm=llm, store=FakeStore([]), settings=_settings())
    assert res.confidence == 0.55


def test_clear_confidence_varies_with_the_evidence():
    strong = FakeLLM([_NON_MATCH, {"confidence": 0.95, "rationale": "city and DOB both differ"}])
    weak = FakeLLM([_NON_MATCH, {"confidence": 0.40, "rationale": "almost nothing comparable"}])
    a = adjudicate(_case(), llm=strong, store=FakeStore([]), settings=_settings())
    b = adjudicate(_case(), llm=weak, store=FakeStore([]), settings=_settings())
    assert a.confidence > b.confidence


def test_clear_rationale_includes_the_models_reasoning():
    llm = FakeLLM([_NON_MATCH,
                   {"confidence": 0.8, "rationale": "different country and entity type"}])
    res = adjudicate(_case(), llm=llm, store=FakeStore([]), settings=_settings())
    assert "different country and entity type" in res.rationale


def test_clear_confidence_recorded_in_the_trace():
    llm = FakeLLM([_NON_MATCH, {"confidence": 0.66, "rationale": "r"}])
    res = adjudicate(_case(), llm=llm, store=FakeStore([]), settings=_settings())
    assert any("0.66" in t for t in res.trace)


def test_weak_low_match_runs_risk_and_reviews_without_rag():
    llm = FakeLLM([
        {"level": "Low", "is_match": True, "rationale": "weak but same entity"},
        _risk("PEP", "Medium"),
        {"disposition": "REVIEW", "confidence": 0.45, "cited_case_ids": [], "rationale": "weak match"},
    ])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert res.risk is not None and res.risk.category == "PEP"   # risk populated
    assert res.confidence == 0.45                                 # LLM-derived, not constant
    assert store.query_calls == 0                                 # RAG skipped for Low
    assert llm.calls == 3                                         # match + risk + no-precedent disposition


def test_no_precedent_populates_risk_and_reviews():
    retrieved = [RetrievedCase(id="9", document="unrelated", distance=0.9,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "names align"},
        _risk("Sanctions/BIS/Terrorism", "High"),
        {"similar_case_ids": [], "are_any_similar": False, "rationale": "no precedent"},
        {"disposition": "REVIEW", "confidence": 0.8, "cited_case_ids": [], "rationale": "SDN, no precedent -> urgent review"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert res.risk.category == "Sanctions/BIS/Terrorism" and res.risk.level == "High"
    assert res.confidence == 0.8
    assert store.query_calls == 1
    assert llm.calls == 4          # match + risk + similarity + no-precedent disposition
    assert len(res.precedents) == 1
    assert res.cited_case_ids == []


def test_full_path_with_precedent_uses_given_risk():
    retrieved = [RetrievedCase(id="11", document="past tax evasion co", distance=0.30,
                               metadata={"verdict": "likely_not_match", "remarks": "different location"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        _risk("Adverse Media", "Low"),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same pattern"},
        {"disposition": "CLEAR", "confidence": 0.82, "cited_case_ids": ["11"], "rationale": "cleared precedent"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "CLEAR"
    assert res.confidence == 0.82
    assert res.risk.category == "Adverse Media"     # from the risk step, not the disposition
    assert res.cited_case_ids == ["11"]
    assert llm.calls == 4


def test_cited_ids_filtered_to_retrieved_set():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "pep"})]
    res = adjudicate(_case(), llm=FakeLLM([
        {"level": "High", "is_match": True, "rationale": "a"},
        _risk("PEP", "High"),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "b"},
        {"disposition": "FLAG", "confidence": 0.7, "cited_case_ids": ["11", "999-hallucinated"], "rationale": "c"},
    ]), store=FakeStore(retrieved), settings=_settings())
    assert res.cited_case_ids == ["11"]
