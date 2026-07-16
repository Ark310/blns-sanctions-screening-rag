import pytest
from pydantic import ValidationError

from models.adjudication import (
    CaseInput, ParsedCase, MatchQuality, SimilarityJudgment,
    RiskClassification, FinalDisposition, PrecedentRef, AdjudicationResult,
)


def test_case_input_all_optional():
    c = CaseInput()
    assert c.search_fields is None and c.xml_score is None


def test_match_quality_literal_and_defaults():
    mq = MatchQuality(level="High", is_match=True, rationale="names align")
    assert mq.agreeing_fields == [] and mq.differing_fields == []
    with pytest.raises(ValidationError):
        MatchQuality(level="Very High", is_match=True, rationale="x")


def test_final_disposition_confidence_bounds():
    fd = FinalDisposition(disposition="FLAG", confidence=0.9, rationale="r")
    assert fd.cited_case_ids == []
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="FLAG", confidence=1.5, rationale="r")
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="MAYBE", confidence=0.5, rationale="r")


def test_adjudication_result_composes():
    mq = MatchQuality(level="Low", is_match=False, rationale="different entity")
    res = AdjudicationResult(disposition="CLEAR", confidence=0.9, match_quality=mq,
                             rationale="not a match", trace=["match_quality=Low"])
    assert res.precedents == [] and res.cited_case_ids == []
    assert res.disposition == "CLEAR"


def test_parsed_case_and_precedent():
    pc = ParsedCase(search={"raw": "ACME"}, matched_names=["Acme Inc"],
                    listing={"raw": "x"}, query_text="q")
    assert pc.query_text == "q"
    p = PrecedentRef(id="1", verdict="likely_not_match", distance=0.3, snippet="s")
    assert p.id == "1"


def test_similarity_judgment_coerces_integer_case_ids():
    # The LLM commonly emits numeric-looking corpus ids as JSON integers.
    sj = SimilarityJudgment.model_validate(
        {"similar_case_ids": [5100101, 5100100], "are_any_similar": True, "rationale": "r"}
    )
    assert sj.similar_case_ids == ["5100101", "5100100"]
    assert all(isinstance(x, str) for x in sj.similar_case_ids)


def test_final_disposition_coerces_integer_cited_ids():
    fd = FinalDisposition.model_validate(
        {"disposition": "FLAG", "confidence": 0.7, "cited_case_ids": [5100101], "rationale": "r"}
    )
    assert fd.cited_case_ids == ["5100101"]


def test_risk_classification_literal_category_and_rationale():
    r = RiskClassification(category="Adverse Media", level="Medium", rationale="tax evasion news")
    assert r.category == "Adverse Media"
    with pytest.raises(ValidationError):
        RiskClassification(category="Not A Category", level="High", rationale="x")


def test_final_disposition_no_longer_has_risk_fields():
    fd = FinalDisposition(disposition="FLAG", confidence=0.7,
                          cited_case_ids=["1"], rationale="r")
    assert not hasattr(fd, "risk_category")
    assert fd.cited_case_ids == ["1"]


def test_result_requires_risk_when_matched():
    from models.adjudication import RiskClassification
    mq_match = MatchQuality(level="High", is_match=True, rationale="same entity")
    # is_match True but risk None -> must fail
    with pytest.raises(ValidationError):
        AdjudicationResult(disposition="REVIEW", confidence=0.5,
                           match_quality=mq_match, risk=None, rationale="r", trace=[])
    # is_match True with risk -> ok
    ok = AdjudicationResult(disposition="REVIEW", confidence=0.5, match_quality=mq_match,
                            risk=RiskClassification(category="PEP", level="Medium", rationale="r"),
                            rationale="r", trace=[])
    assert ok.risk.category == "PEP"


def test_result_allows_null_risk_for_non_match():
    mq_no = MatchQuality(level="Low", is_match=False, rationale="different entity")
    res = AdjudicationResult(disposition="CLEAR", confidence=0.9, match_quality=mq_no,
                             risk=None, rationale="not a match", trace=[])
    assert res.risk is None


def test_prompt_overrides_all_optional():
    from models.adjudication import PromptOverrides, HybridAdjudicateRequest, CaseInput
    o = PromptOverrides()
    assert o.match_quality is None and o.final_disposition is None
    req = HybridAdjudicateRequest(case=CaseInput(id="x"))
    assert req.case.id == "x"
    assert req.prompts.risk_classification is None


def test_hybrid_request_accepts_overrides():
    from models.adjudication import PromptOverrides, HybridAdjudicateRequest, CaseInput
    req = HybridAdjudicateRequest(
        case=CaseInput(id="x"),
        prompts=PromptOverrides(match_quality="Custom match instruction"),
    )
    assert req.prompts.match_quality == "Custom match instruction"
