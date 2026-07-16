from models.adjudication import ParsedCase, MatchQuality, SimilarityJudgment
from models.schemas import RetrievedCase
from app.prompts import (
    match_quality_prompt, similarity_judge_prompt, final_disposition_prompt, MAX_NOTES,
    risk_classification_prompt, disposition_no_precedent_prompt, RISK_CATEGORY_GUIDE,
)
from models.adjudication import RiskClassification


def _parsed():
    return ParsedCase(
        search={"raw": "ACME CORP, COSTA RICA"},
        matched_names=["Acme Trabajo S.A."],
        listing={"listed_name": "Acme Trabajo S.A.", "countries": ["Costa Rica"],
                 "position": "under investigation", "notes": "tax evasion case", "akas": []},
        query_text="q", xml_score=98.0,
    )


def _retrieved():
    return [
        RetrievedCase(id="11", document="past tax evasion company", distance=0.31,
                      metadata={"verdict": "likely_not_match", "remarks": "different location"}),
        RetrievedCase(id="22", document="pep company germany", distance=0.55,
                      metadata={"verdict": "pep", "remarks": "positive match"}),
    ]


def test_match_quality_prompt_grounds_on_fields():
    system, user = match_quality_prompt(_parsed())
    assert "JSON" in system
    assert "ACME CORP" in user and "Acme Trabajo" in user
    assert "score" in user.lower()  # vendor score included as a signal


def test_similarity_prompt_lists_ids_and_forbids_invention():
    system, user = similarity_judge_prompt(_parsed(), _retrieved())
    assert "11" in user and "22" in user
    assert "only" in system.lower()  # only use provided IDs
    assert "provided" in system.lower()  # reason only from provided alert/cases, no outside knowledge
    assert "likely_not_match" in user  # past verdicts shown


def test_final_disposition_prompt_includes_match_and_cases():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    risk = RiskClassification(category="Adverse Media", level="Medium", rationale="news")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same pattern")
    system, user = final_disposition_prompt(_parsed(), mq, risk, _retrieved(), sj)
    assert "FLAG" in system and "REVIEW" in system and "CLEAR" in system
    assert "High" in user  # match level surfaced
    assert "11" in user

    # the header must call out exactly which retrieved case_ids the similarity
    # judge actually vetted as comparable, distinct from the full retrieved listing
    header_line = next(
        line for line in user.splitlines() if line.startswith("RETRIEVED PAST CASES (")
    )
    assert "11" in header_line  # judged-comparable id is named in the header
    assert "22" not in header_line  # retrieved-but-not-judged id must not be in the header

    # case 22 was retrieved but not judged similar; it must still be listed for context
    assert "case_id=22" in user
    assert "COMPARABLE PAST CASES:" not in user  # old ambiguous label must be gone


def test_notes_truncated():
    parsed = _parsed()
    parsed.listing["notes"] = "x" * (MAX_NOTES + 500)
    _, user = match_quality_prompt(parsed)
    # the long notes must not appear in full
    assert "x" * (MAX_NOTES + 500) not in user


def test_risk_classification_prompt_lists_all_categories():
    system, user = risk_classification_prompt(_parsed())
    for cat in ["Sanctions/BIS/Terrorism", "PEP", "Unauthorized Bank",
                "Regulatory/SOE/FATF", "Adverse Media", "Other"]:
        assert cat in system  # taxonomy + definitions present in the guide
    assert "JSON" in system
    assert "tax evasion" in user.lower()  # grounded in the listing


def test_no_precedent_prompt_forces_review_and_uses_risk():
    mq = MatchQuality(level="High", is_match=True, rationale="same entity")
    risk = RiskClassification(category="Sanctions/BIS/Terrorism", level="High", rationale="SDN hit")
    system, user = disposition_no_precedent_prompt(_parsed(), mq, risk)
    assert "REVIEW" in system
    assert "not" in system.lower() and "flag" in system.lower()  # must not auto-FLAG
    assert "Sanctions/BIS/Terrorism" in user and "High" in user  # risk surfaced


def test_final_disposition_prompt_takes_and_shows_risk():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    risk = RiskClassification(category="PEP", level="Medium", rationale="official")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same pattern")
    system, user = final_disposition_prompt(_parsed(), mq, risk, _retrieved(), sj)
    assert "PEP" in user  # given risk surfaced (not re-derived)
    assert "11" in user


def test_final_disposition_prompt_has_precedent_consensus_rule():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    risk = RiskClassification(category="Adverse Media", level="Low", rationale="news")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same")
    system, _ = final_disposition_prompt(_parsed(), mq, risk, _retrieved(), sj)
    s = system.lower()
    # cleared-history should weigh against FLAG unless risk is high
    assert "likely_not_match" in s
    assert "high" in s and ("flag" in s and "review" in s)


def test_risk_prompt_includes_raw_listing_reason_field():
    # Risk-bearing "Reason:" lines that parse_listing doesn't extract must still
    # reach the model via the full verbatim listing text.
    from models.adjudication import ParsedCase
    parsed = ParsedCase(
        search={"raw": "John Michael Smith"},
        matched_names=["John Michael Smith"],
        listing={"raw": "Entity Type: Individual. Reason: Terrorism Financing. Listed: 2019-03-11.",
                 "listed_name": None, "countries": [], "akas": [], "position": None, "notes": None},
        query_text="q", xml_score=98.0,
    )
    _, user = risk_classification_prompt(parsed)
    assert "Terrorism Financing" in user
