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
    fd = FinalDisposition(disposition="FLAG", confidence=0.9, risk_category="PEP",
                          risk_level="High", rationale="r")
    assert fd.cited_case_ids == []
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="FLAG", confidence=1.5, risk_category="PEP",
                         risk_level="High", rationale="r")
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="MAYBE", confidence=0.5, risk_category="PEP",
                         risk_level="High", rationale="r")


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
