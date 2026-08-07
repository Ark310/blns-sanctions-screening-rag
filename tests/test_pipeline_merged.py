from models.adjudication import CaseInput, FastAdjudicationResult
from models.schemas import RetrievedCase
from app.pipeline_merged import adjudicate_merged
from app.config import Settings


class FakeLLM:
    """Returns a queued pydantic-validated object per chat_json call, recording prompts."""
    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.calls = 0
        self.prompts = []

    def chat_json(self, system, user, schema, think=None):
        self.prompts.append(user)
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


def _s():
    return Settings(_env_file=None)


def _case():
    return CaseInput(id="X1", search_fields_value="ACME CORP,COSTA RICA",
                     xml_entity_name="Acme S.A.", xml_score=98.0,
                     xml_listing="Name: Acme S.A.   Notes:tax evasion.   Country: Costa Rica   ")


# Second queued output for the non-match CLEAR path, which now asks the model
# how sure it is instead of reporting a constant.
_NM_CONF = {"confidence": 0.62, "rationale": "entity types differ decisively"}


def _mar(level, is_match, cat="Adverse Media", risk_level="Medium"):
    return {"match": {"level": level, "is_match": is_match, "rationale": "m"},
            "risk": {"category": cat, "level": risk_level, "rationale": "r"}}


def test_merged_non_match_clears():
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    store = FakeStore([])
    res = adjudicate_merged(_case(), llm=llm, store=store, settings=_s())
    assert res.disposition == "CLEAR"
    assert res.risk is None
    # Retrieval now runs even for non-matches, so history can veto a wrong clear.
    assert store.query_calls == 1
    assert llm.calls == 2           # match+risk, then the non-match confidence call


def test_merged_clear_confidence_comes_from_the_model():
    llm = FakeLLM([_mar("Low", False), {"confidence": 0.41, "rationale": "thin evidence"}])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore([]), settings=_s())
    assert res.confidence == 0.41


def test_merged_clear_confidence_prompt_includes_the_deterministic_trace():
    """/fast can ground the judgement in computed evidence -- which fields actually
    mismatched and how much was checkable -- rather than asking the model to
    introspect on a rationale string alone."""
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    adjudicate_merged(_case(), llm=llm, store=FakeStore([]), settings=_s())
    assert "Deterministic comparison trace" in llm.prompts[1]


def test_merged_clear_rationale_includes_the_models_reasoning():
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore([]), settings=_s())
    assert "entity types differ decisively" in res.rationale


def test_clear_confidence_constant_is_gone():
    import app.pipeline as p
    assert not hasattr(p, "CLEAR_CONFIDENCE"), "the hardcoded constant should be removed"


def test_merged_low_match_reviews_without_rag_two_calls():
    llm = FakeLLM([
        _mar("Low", True, "PEP", "Medium"),
        {"disposition": "REVIEW", "confidence": 0.45, "cited_case_ids": [], "rationale": "weak"},
    ])
    store = FakeStore([])
    res = adjudicate_merged(_case(), llm=llm, store=store, settings=_s())
    assert res.disposition == "REVIEW"
    assert res.risk is not None and res.risk.category == "PEP"
    assert res.confidence == 0.45
    assert store.query_calls == 1   # retrieval moved ahead of the match decision
    assert llm.calls == 2           # merged match+risk, then no-precedent disposition


def test_merged_no_precedent_forces_review_two_calls():
    retrieved = [RetrievedCase(id="9", document="unrelated", distance=0.9,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        _mar("High", True, "Sanctions/BIS/Terrorism", "High"),
        {"similarity": {"similar_case_ids": [], "are_any_similar": False, "rationale": "none"},
         "disposition": {"disposition": "FLAG", "confidence": 0.9, "cited_case_ids": [], "rationale": "x"}},
    ])
    store = FakeStore(retrieved)
    res = adjudicate_merged(_case(), llm=llm, store=store, settings=_s())
    assert res.disposition == "REVIEW"          # forced by safety cap, not FLAG
    assert res.risk.category == "Sanctions/BIS/Terrorism"
    assert store.query_calls == 1
    assert llm.calls == 2
    assert res.cited_case_ids == []


def test_merged_full_path_with_precedent_two_calls():
    retrieved = [RetrievedCase(id="11", document="past tax evasion co", distance=0.30,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        _mar("High", True, "Adverse Media", "Low"),
        {"similarity": {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same"},
         "disposition": {"disposition": "CLEAR", "confidence": 0.82,
                         "cited_case_ids": ["11"], "rationale": "cleared precedent"}},
    ])
    store = FakeStore(retrieved)
    res = adjudicate_merged(_case(), llm=llm, store=store, settings=_s())
    assert res.disposition == "CLEAR"
    assert res.confidence == 0.82
    assert res.risk.category == "Adverse Media"
    assert res.cited_case_ids == ["11"]
    assert llm.calls == 2


def test_merged_returns_comparison_trace_on_match_path():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "pep"})]
    llm = FakeLLM([
        _mar("High", True, "PEP", "High"),
        {"similarity": {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "b"},
         "disposition": {"disposition": "FLAG", "confidence": 0.7,
                         "cited_case_ids": ["11"], "rationale": "c"}},
    ])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert isinstance(res, FastAdjudicationResult)
    assert [r.field for r in res.comparison_trace.comparisons]
    assert [c.check for c in res.comparison_trace.blocking_checks]


def test_merged_returns_comparison_trace_on_early_clear_path():
    """The single-call non-match path must still carry the trace -- that is the
    path where an analyst most needs to see what was actually compared."""
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore([]), settings=_s())
    assert isinstance(res, FastAdjudicationResult)
    assert res.comparison_trace.comparisons
    assert len(res.comparison_trace.blocking_checks) == 4


def test_merged_injects_trace_into_the_match_prompt():
    """The LLM must receive the deterministic facts, not infer field agreement."""
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    adjudicate_merged(_case(), llm=llm, store=FakeStore([]), settings=_s())
    assert "Deterministic comparison trace" in llm.prompts[0]
    assert "must NOT" in llm.prompts[0]


def test_merged_trace_marks_absent_country_unknown_not_agreeing():
    """Regression for the fabricated 'Costa Rica vs Costa Rica': when the listing
    carries no country, the trace must say unknown."""
    case = CaseInput(id="X2", search_fields="Name, Country",
                     search_fields_value="Globex Imports SA | Costa Rica",
                     xml_entity_name="Globex Imports, S.A.",
                     xml_listing="Entity Type: Company. Reason: Adverse Media.")
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    row = next(r for r in res.comparison_trace.comparisons if r.field == "address.country")
    assert row.result == "unknown"


def _mar_fields(agreeing, differing):
    # level=Low keeps this on the no-RAG weak-match path, so the second queued
    # output is a FinalDisposition rather than a SimilarityAndDisposition.
    return {"match": {"level": "Low", "is_match": True, "agreeing_fields": agreeing,
                      "differing_fields": differing, "rationale": "m"},
            "risk": {"category": "PEP", "level": "Medium", "rationale": "r"}}


def test_unknown_fields_are_never_reported_as_agreeing_or_differing():
    """Observed with qwen3:8b: the model lists every unverifiable field under
    differing_fields despite the prompt forbidding it. The deterministic trace is
    authoritative, so these lists are derived from it rather than trusted."""
    case = CaseInput(id="X3", search_fields="Name, Country",
                     search_fields_value="Globex Imports SA | Costa Rica",
                     xml_entity_name="Globex Imports, S.A.",
                     xml_listing="Entity Type: Company. Reason: Adverse Media.")
    llm = FakeLLM([
        _mar_fields(agreeing=["name", "country", "entity_type"],
                    differing=["address", "address.city", "id", "alias", "other"]),
        {"disposition": "REVIEW", "confidence": 0.5, "cited_case_ids": [], "rationale": "x"},
    ])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    unknown = {r.field for r in res.comparison_trace.comparisons if r.result == "unknown"}
    reported = set(res.match_quality.agreeing_fields) | set(res.match_quality.differing_fields)
    assert not (reported & unknown), f"unknown fields reported as resolved: {reported & unknown}"


def test_agreeing_fields_derived_from_resolved_trace_rows():
    case = CaseInput(id="X4", search_fields="Name", search_fields_value="Globex Imports SA",
                     xml_entity_name="Globex Imports, S.A.")
    llm = FakeLLM([
        _mar_fields(agreeing=[], differing=["name"]),   # LLM contradicts the trace
        {"disposition": "REVIEW", "confidence": 0.5, "cited_case_ids": [], "rationale": "x"},
    ])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    assert "name" in res.match_quality.agreeing_fields      # trace says exact
    assert "name" not in res.match_quality.differing_fields


def test_mismatched_fields_reported_as_differing():
    case = CaseInput(id="X5", search_fields="Name,Country",
                     search_fields_value="Acme Ltd,Panama",
                     xml_entity_name="Acme Limited",
                     xml_listing="Name: Acme Limited   Country: Costa Rica   ")
    llm = FakeLLM([
        _mar_fields(agreeing=["address.country"], differing=[]),   # LLM contradicts the trace
        {"disposition": "REVIEW", "confidence": 0.5, "cited_case_ids": [], "rationale": "x"},
    ])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    assert "address.country" in res.match_quality.differing_fields
    assert "address.country" not in res.match_quality.agreeing_fields


def test_merged_trace_appears_in_serialized_response():
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore([]), settings=_s())
    dumped = res.model_dump()
    assert "comparison_trace" in dumped
    assert "deterministic_score" in dumped["comparison_trace"]


def _doc(screened, listed="Some Listed Entity"):
    return f"Screened party: {screened}. Matched listed entity: {listed}. Listing countries: X."


def test_retrieval_runs_before_the_match_decision():
    """RAG used to sit behind the is_match gate, so a non-match never consulted
    history at all. Retrieval must happen for every case."""
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    store = FakeStore([])
    adjudicate_merged(_case(), llm=llm, store=store, settings=_s())
    assert store.query_calls == 1


def test_precedents_returned_on_the_clear_path():
    retrieved = [RetrievedCase(id="77", document=_doc("SOMEONE ELSE"), distance=0.4,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.disposition == "CLEAR"
    assert [p.id for p in res.precedents] == ["77"]


def test_match_prompt_receives_same_entity_precedents():
    """History for THIS entity is direct evidence on 'is it the same entity?', so
    it belongs in the match prompt. Unrelated precedents do not — see
    test_match_prompt_gets_only_same_entity_precedents."""
    retrieved = [RetrievedCase(id="77", document=_doc("ACME CORP"), distance=0.1,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert "case_id=77" in llm.prompts[0]


def test_prior_positive_adjudication_blocks_the_auto_clear():
    """The David Hale case: the same entity was previously confirmed a match, so
    the model must not be allowed to silently clear it."""
    retrieved = [RetrievedCase(id="5100404", document=_doc("ACME CORP"), distance=0.31,
                               metadata={"verdict": "likely_match"})]
    llm = FakeLLM([
        _mar("Low", False),                                       # model says: not a match
        {"disposition": "REVIEW", "confidence": 0.6, "cited_case_ids": [], "rationale": "r"},
    ])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.disposition == "REVIEW"
    assert any("contradicts prior adjudication" in t for t in res.trace)
    assert "5100404" in res.cited_case_ids


def test_match_prompt_gets_only_same_entity_precedents():
    """Injecting all retrieved precedents biased the match decision toward
    non-match: the corpus is overwhelmingly likely_not_match, so five unrelated
    'not a match' examples talked the model out of a genuine hit. Only precedents
    for the SAME entity are relevant to 'is this the same entity?'."""
    retrieved = [RetrievedCase(id="9001", document=_doc("COMPLETELY UNRELATED LTD"),
                               distance=0.33, metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([_mar("High", True, "Sanctions/BIS/Terrorism", "High"),
                   {"similarity": {"similar_case_ids": [], "are_any_similar": False, "rationale": "n"},
                    "disposition": {"disposition": "REVIEW", "confidence": 0.9,
                                    "cited_case_ids": [], "rationale": "r"}}])
    adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert "case_id=9001" not in llm.prompts[0]      # not in the MATCH prompt
    assert "case_id=9001" in llm.prompts[1]          # still in the SIMILARITY prompt


def test_high_risk_exact_name_match_is_not_auto_cleared():
    """A sanctioned individual with an exact name match must never be silently
    cleared on the model's is_match call alone. Observed live: 'Farid Rahman' vs a
    sanctions listing was CLEARed because the model read 'Nationality: Pakistan'
    as contradicting a UAE residence."""
    case = CaseInput(id="ak", search_fields="Customer Name, Country",
                     search_fields_value="Farid Rahman | UAE",
                     xml_entity_name="Farid Rahman", xml_score=98,
                     xml_listing="Entity Type: Individual. Listed as a sanctioned individual.")
    llm = FakeLLM([
        _mar("Low", False, "Sanctions/BIS/Terrorism", "High"),   # model says NOT a match
        {"disposition": "REVIEW", "confidence": 0.8, "cited_case_ids": [], "rationale": "r"},
    ])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "REVIEW"
    assert res.risk is not None and res.risk.level == "High"
    assert any("high risk" in t.lower() for t in res.trace)


def test_low_risk_non_match_still_clears():
    """The guard must not turn every non-match into a REVIEW."""
    case = CaseInput(id="lr", search_fields="Name", search_fields_value="Farid Rahman",
                     xml_entity_name="Farid Rahman", xml_listing="Entity Type: Individual.")
    llm = FakeLLM([_mar("Low", False, "Other", "Low"), _NM_CONF])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "CLEAR"


def test_high_risk_but_weak_name_match_still_clears():
    """High risk alone is not enough — the name must actually match."""
    case = CaseInput(id="hr", search_fields="Name", search_fields_value="Jane Q Public",
                     xml_entity_name="Farid Rahman",
                     xml_listing="Entity Type: Individual. Listed as a sanctioned individual.")
    llm = FakeLLM([_mar("Low", False, "Sanctions/BIS/Terrorism", "High"), _NM_CONF])
    res = adjudicate_merged(case, llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "CLEAR"


def test_prior_negative_adjudication_is_named_in_the_rationale():
    """The analyst must be told this entity is already in the history and how it
    was dispositioned -- even (especially) when it was a prior false positive."""
    retrieved = [RetrievedCase(id="5100505", document=_doc("DAVID, HALE, 41 BRAMBLE COURT, CANADA"),
                               distance=0.07, metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    case = CaseInput(id="w", search_fields="Name", search_fields_value="David Hale",
                     xml_entity_name="Hale, David")
    res = adjudicate_merged(case, llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.disposition == "CLEAR"
    assert "5100505" in res.rationale
    assert "likely_not_match" in res.rationale
    assert any("prior history" in t for t in res.trace)


def test_no_prior_history_note_when_the_entity_is_new():
    retrieved = [RetrievedCase(id="500", document=_doc("SOMEONE ENTIRELY ELSE"), distance=0.4,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert "prior history" not in " ".join(res.trace)


def test_prior_negative_adjudication_does_not_block_the_clear():
    retrieved = [RetrievedCase(id="900", document=_doc("ACME CORP"), distance=0.31,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.disposition == "CLEAR"


def test_positive_precedent_for_a_different_entity_does_not_block():
    """Only a name-identical precedent counts. A confirmed match on an unrelated
    entity must not escalate every clear."""
    retrieved = [RetrievedCase(id="901", document=_doc("TOTALLY DIFFERENT LTD"), distance=0.31,
                               metadata={"verdict": "likely_match"})]
    llm = FakeLLM([_mar("Low", False), _NM_CONF])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.disposition == "CLEAR"


def test_merged_cited_ids_filtered_to_retrieved_set():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "pep"})]
    llm = FakeLLM([
        _mar("High", True, "PEP", "High"),
        {"similarity": {"similar_case_ids": ["11", "999-halluc"], "are_any_similar": True, "rationale": "b"},
         "disposition": {"disposition": "FLAG", "confidence": 0.7,
                         "cited_case_ids": ["11", "999-halluc"], "rationale": "c"}},
    ])
    res = adjudicate_merged(_case(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert res.cited_case_ids == ["11"]            # hallucinated id filtered out
    assert res.similarity.similar_case_ids == ["11"]
