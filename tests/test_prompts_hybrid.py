from models.adjudication import (
    ParsedCase, MatchQuality, RiskClassification, SimilarityJudgment, BlockingResult, BlockingCheck,
)
from models.schemas import RetrievedCase
from app.prompts_hybrid import (
    match_quality_h, risk_classification_h, final_disposition_h, CONTRACT_MATCH,
)


def _parsed():
    return ParsedCase(search={"raw": "ACME CORP, COSTA RICA"}, matched_names=["Acme S.A."],
                      listing={"raw": "Reason: tax evasion", "listed_name": "Acme S.A.",
                               "countries": ["Costa Rica"], "akas": [], "position": None, "notes": "tax evasion"},
                      query_text="q", xml_score=98.0)


def _blocking():
    return BlockingResult(checks=[BlockingCheck(name="entity_type", result="fail", detail="company vs person")],
                          summary="Hard-fact conflicts on: entity_type")


def test_default_instruction_used_when_no_override():
    system, user = match_quality_h(_parsed(), _blocking(), instruction=None)
    assert "JSON" in system                    # contract always present
    assert CONTRACT_MATCH in system            # code-locked contract appended
    assert "entity_type: FAIL" in user         # blocking injected as facts
    assert "ACME CORP" in user                 # data injected


def test_override_replaces_instruction_but_keeps_contract():
    system, user = match_quality_h(_parsed(), _blocking(), instruction="MY CUSTOM RULES")
    assert "MY CUSTOM RULES" in system         # override applied
    assert CONTRACT_MATCH in system            # contract STILL appended (cannot be removed)
    assert '"is_match"' in system              # JSON schema still required


def test_risk_prompt_includes_full_listing_and_blocking():
    system, user = risk_classification_h(_parsed(), _blocking(), instruction=None)
    assert "tax evasion" in user               # raw listing surfaced
    assert "blocking" in user.lower()


def test_final_disposition_uses_given_risk():
    mq = MatchQuality(level="High", is_match=True, rationale="x")
    risk = RiskClassification(category="Adverse Media", level="Medium", rationale="news")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same")
    retrieved = [RetrievedCase(id="11", document="past", distance=0.3, metadata={"verdict": "likely_not_match"})]
    system, user = final_disposition_h(_parsed(), mq, risk, retrieved, sj, instruction=None)
    assert "Adverse Media" in user
    assert "11" in user


def test_risk_override_still_contains_category_enum():
    # Full request-control: even if the caller overrides the risk instruction and
    # omits the categories, the code-locked contract must still list them so the
    # model can't emit an off-taxonomy value that fails validation.
    system, _ = risk_classification_h(_parsed(), _blocking(), instruction="Only output the scariest category.")
    assert "Only output the scariest category." in system      # override applied
    for cat in ["Sanctions/BIS/Terrorism", "PEP", "Adverse Media", "Other"]:
        assert cat in system                                    # enum still present (locked)
