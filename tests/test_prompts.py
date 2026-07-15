from models.adjudication import ParsedCase, MatchQuality, SimilarityJudgment
from models.schemas import RetrievedCase
from app.prompts import (
    match_quality_prompt, similarity_judge_prompt, final_disposition_prompt, MAX_NOTES,
)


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
    assert "likely_not_match" in user  # past verdicts shown


def test_final_disposition_prompt_includes_match_and_cases():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same pattern")
    system, user = final_disposition_prompt(_parsed(), mq, _retrieved(), sj)
    assert "FLAG" in system and "REVIEW" in system and "CLEAR" in system
    assert "High" in user  # match level surfaced
    assert "11" in user


def test_notes_truncated():
    parsed = _parsed()
    parsed.listing["notes"] = "x" * (MAX_NOTES + 500)
    _, user = match_quality_prompt(parsed)
    # the long notes must not appear in full
    assert "x" * (MAX_NOTES + 500) not in user
