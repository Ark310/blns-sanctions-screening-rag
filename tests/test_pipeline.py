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


def test_short_circuit_clear_when_not_a_match():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "company vs individual"}])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert isinstance(res, AdjudicationResult)
    assert res.disposition == "CLEAR"
    assert store.query_calls == 0          # RAG skipped
    assert llm.calls == 1                    # only match-quality ran
    assert res.id == "X1"


def test_weak_low_match_routes_to_review():
    llm = FakeLLM([{"level": "Low", "is_match": True, "rationale": "weak"}])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert store.query_calls == 0            # RAG skipped
    assert llm.calls == 1                    # only match-quality ran
    assert res.confidence == 0.4


def test_review_when_genuine_match_but_no_similar_precedent():
    retrieved = [RetrievedCase(id="9", document="unrelated", distance=0.9,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "names align"},
        {"similar_case_ids": [], "are_any_similar": False, "rationale": "no precedent"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert store.query_calls == 1
    assert llm.calls == 2                    # match + similarity, no final disposition
    assert len(res.precedents) == 1


def test_full_path_final_disposition():
    retrieved = [
        RetrievedCase(id="11", document="past tax evasion co", distance=0.30,
                      metadata={"verdict": "likely_not_match", "remarks": "different location"}),
    ]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same pattern"},
        {"disposition": "CLEAR", "confidence": 0.8, "risk_category": "Adverse Media",
         "risk_level": "Low", "cited_case_ids": ["11"], "rationale": "precedent cleared"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "CLEAR"
    assert res.confidence == 0.8
    assert res.risk.category == "Adverse Media"
    assert res.cited_case_ids == ["11"]
    assert llm.calls == 3


def test_cited_ids_filtered_to_retrieved_set():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "pep"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "a"},
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "b"},
        {"disposition": "FLAG", "confidence": 0.7, "risk_category": "PEP", "risk_level": "High",
         "cited_case_ids": ["11", "999-hallucinated"], "rationale": "c"},
    ])
    res = adjudicate(_case(), llm=llm, store=FakeStore(retrieved), settings=_settings())
    assert res.cited_case_ids == ["11"]      # invented id dropped
