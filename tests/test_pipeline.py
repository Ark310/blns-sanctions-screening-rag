from models.adjudication import CaseInput
from app.pipeline import parse_case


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
