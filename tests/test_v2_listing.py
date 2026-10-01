"""LexisNexis listings are split by the v2 parser (app/ln_parser_v2.py) before scoring:
every row is scored and the best one decides. Other listings are read the old way."""
import pytest

from app.comparison import build_comparison_trace
from app.ln_parser_v2 import parse_listing as v2_parse_listing
from app.pipeline import parse_case
from ingest.parse import parse_listing
from models.adjudication import CaseInput

SEP = "-" * 50
LISTING = (
    "Entity Name: ASIA SUN TRADING CO. LTD. Reference No.:41536 Reason: BURMA-EO14014 "
    "Notes:Program: BURMA-EO14014 Address Information  " + SEP + "  Address Type: Unknown "
    "Street 1: Ubc Tower, Unit 04-01 Street 2: 4th Floor; Bo Cho Quarter City: Bahan "
    "State: Yangon Region Country: Burma AKA Listing  AKA  " + SEP + "   Full: ASIA SUN "
    "TRADING COMPANY LIMITED   First:    Last:   " + SEP + "  AKA  " + SEP + "   Full: "
    "ASIA SUN TRADING   First:    Last:   " + SEP)
FIELDS = ("Beneficiary Name,Beneficiary Address 1,Beneficiary Country,Beneficiary City,"
          "Beneficiary Post Code,Beneficiary Province")


def _trace(country="Burma", listing=LISTING, **kw):
    c = CaseInput(id="T", search_fields=kw.pop("search_fields", FIELDS),
                  search_fields_value=kw.pop("search_fields_value",
                                             f"Asia Trading,2750 Ingleton Ave,{country},Burnaby,V5C 5X4,"
                                             "British Columbia"),
                  xml_entity_name=kw.pop("xml_entity_name", "ASIA SUN TRADING CO. LTD."),
                  xml_listing=listing, **kw)
    return build_comparison_trace(c, parse_case(c))


def _row(t, field):
    return next(r for r in t.comparisons if r.field == field)


def _person(extra=""):
    return ("Entity Name: Jon Awyler  Reference No.:7  Reason: X  Notes:n  Address Information  " + SEP +
            "  Address Type: Unknown City: Toronto Country: Canada  " + SEP + "  AKA Listing NOT AVAILABLE  "
            + extra)


def test_the_name_ends_at_reference_no_after_a_single_space():
    assert v2_parse_listing(LISTING)["name"] == "ASIA SUN TRADING CO. LTD."


def test_country_is_read_from_the_address_block():
    t = _trace()
    assert _row(t, "address.country").candidate_value == "Burma"
    assert _row(t, "address.country").score_contribution == pytest.approx(0.05)
    assert t.deterministic_score == pytest.approx(1.17, abs=0.005)


def test_every_v2_row_is_scored_and_the_best_one_is_marked():
    t = _trace()
    assert [r.name for r in t.listing_rows] == ["ASIA SUN TRADING CO. LTD.", "ASIA SUN TRADING COMPANY LIMITED",
                                                "ASIA SUN TRADING"]
    assert sum(r.best for r in t.listing_rows) == 1
    best = next(r for r in t.listing_rows if r.best)
    assert best.score == max(r.score for r in t.listing_rows) == t.deterministic_score


def test_the_highest_scoring_alias_row_wins():
    t = _trace(search_fields_value="Asia Sun Trading Company Limited,x,Burma,Burnaby,V5C,British Columbia",
               xml_entity_name="ASIA SUN TRADING CO. LTD.")
    best = next(r for r in t.listing_rows if r.best)
    assert best.name == "ASIA SUN TRADING COMPANY LIMITED"


def test_v2_entity_type_counts_against_a_declared_type():
    t = _trace(xml_entity_type="Individual")
    assert _row(t, "entity_type").candidate_value == "company"
    assert _row(t, "entity_type").score_contribution == pytest.approx(-0.30)


def test_no_declared_type_on_our_side_scores_nothing():
    assert _row(_trace(), "entity_type").score_contribution == 0.0


def test_the_id_row_uses_the_listing_passport_not_the_reference_no():
    extra = "Additional Information  " + SEP + "  Passport Number: 4200202  " + SEP
    t = _trace(search_fields="Name, Passport", search_fields_value="Jon Awyler | 4200202",
               xml_entity_name="Jon Awyler", listing=_person(extra))
    assert _row(t, "id").score_contribution == pytest.approx(0.30)
    ref = _trace(search_fields="Name, Reference", search_fields_value="Jon Awyler | 7",
                 xml_entity_name="Jon Awyler", listing=_person())
    assert all(r.field != "id" or r.candidate_value == "unknown" for r in ref.comparisons)


def test_a_flat_listing_is_read_the_old_way():
    t = _trace(listing="Listed Name: Asia Sun Trading  Country: Burma  ")
    assert t.listing_rows == []
    assert _row(t, "address.country").score_contribution == pytest.approx(0.05)


def test_ingest_reads_listed_name_aliases_and_countries_with_v2():
    p = parse_listing(LISTING)
    assert p["listed_name"] == "ASIA SUN TRADING CO. LTD."
    assert p["akas"] == ["ASIA SUN TRADING COMPANY LIMITED", "ASIA SUN TRADING"]
    assert p["countries"] == ["Burma"]
