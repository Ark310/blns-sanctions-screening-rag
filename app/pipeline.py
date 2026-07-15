from ingest.parse import (
    normalize_text, parse_search_fields, parse_listing, build_case_text,
)
from models.adjudication import CaseInput, ParsedCase


def parse_case(case: CaseInput) -> ParsedCase:
    search = parse_search_fields(case.search_fields, case.search_fields_value)
    matched = [
        n for n in (
            normalize_text(case.xml_entity_name),
            normalize_text(case.xml_best_name),
            normalize_text(case.xml_full_name),
        ) if n
    ]
    listing = parse_listing(case.xml_listing)
    query_text = build_case_text(search, matched, listing)
    return ParsedCase(
        search=search,
        matched_names=list(dict.fromkeys(matched)),
        listing=listing,
        query_text=query_text,
        xml_entity_score=case.xml_entity_score,
        xml_score=case.xml_score,
    )
