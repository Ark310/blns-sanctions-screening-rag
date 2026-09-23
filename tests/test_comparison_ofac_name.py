"""Tests for the OFAC-style name rule and the -0.30 entity-type penalty.

OFAC-style name similarity (modelled on OFAC Sanctions List Search, FAQ 249):
  1. whole  = whole-string Jaro-Winkler
  2. parts  = each SCREENED token paired best-first, one-to-one, with a listed
              token; composite = sum / number of SCREENED tokens
  3. per pair, similarity = max(Jaro-Winkler, PHONETIC_CREDIT if Soundex matches)
  name = max(whole, parts)

Entity type: match 0.00, mismatch -0.30 (was -0.20). Never adds.

Pure functions only: no LLM, no Ollama, no Chroma.
"""
import pytest

from app.comparison import (
    MATCH_THRESHOLD, PHONETIC_CREDIT, _MAX_IMPACT, _POINTS, build_comparison_trace,
    ofac_name_similarity, soundex,
)
from app.pipeline import parse_case
from models.adjudication import CaseInput


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(t, field):
    return next((r for r in t.comparisons if r.field == field), None)


def _name_only(screened, listed):
    return _trace(id="n", search_fields="Name", search_fields_value=screened,
                  xml_entity_type="Individual", xml_entity_name=listed,
                  xml_listing=f"Entity Type: Individual  Listed Name: {listed}  ")


# --- constants --------------------------------------------------------------

def test_phonetic_credit_is_ninety():
    assert PHONETIC_CREDIT == pytest.approx(0.90)


def test_entity_type_penalty_is_thirty_and_never_adds():
    assert _POINTS["entity_type"] == (pytest.approx(0.00), pytest.approx(-0.30))


def test_coverage_denominator_tracks_the_new_penalty():
    assert _MAX_IMPACT["entity_type"] == pytest.approx(0.30)
    assert sum(_MAX_IMPACT.values()) == pytest.approx(2.13)


# --- soundex ----------------------------------------------------------------

@pytest.mark.parametrize("a,b", [("ban", "bin"), ("taven", "tavin"),
                                 ("nawoon", "naun"), ("smith", "smyth")])
def test_soundex_equal_for_sound_alikes(a, b):
    assert soundex(a) == soundex(b)


def test_soundex_differs_for_different_names():
    assert soundex("jon") != soundex("peter")


# --- the name function ------------------------------------------------------

@pytest.mark.parametrize("screened,listed,expected", [
    ("ocawa ban taven", "bin taven ocawa", 0.9667),
    ("ocawa ban taven", "bin tavin ucawa bin muhammad bin akav", 0.8889),
    ("nawoon idrafiy", "naun idrafiy", 0.9500),
    ("jon awyler", "jon awyler", 1.0000),
    ("jon awyler", "Awyler Jon", 1.0000),
    ("jon awyler", "peter saunders", 0.4103),
    ("rafiy farvi", "rafiy farvi trading llc", 1.0000),   # no guard, by decision
])
def test_ofac_name_values(screened, listed, expected):
    assert ofac_name_similarity(screened, listed) == pytest.approx(expected, abs=0.0005)


def test_extra_listed_tokens_do_not_count_against_the_screened_name():
    """The composite divides by the tokens the screened party supplied."""
    assert ofac_name_similarity("ocawa ban taven",
                                "bin tavin ucawa bin muhammad bin akav") >= MATCH_THRESHOLD


def test_keeps_the_higher_of_whole_string_and_parts():
    """jon awyler vs peter saunders: parts 0.31, whole-string 0.41 -> 0.41."""
    assert ofac_name_similarity("jon awyler", "peter saunders") == pytest.approx(0.4103, abs=0.0005)


def test_empty_sides_score_zero():
    assert ofac_name_similarity("", "jon") == 0.0
    assert ofac_name_similarity("jon", "") == 0.0


# --- on the trace -----------------------------------------------------------

def test_long_arabic_form_now_matches_on_the_trace():
    row = _row(_name_only("ocawa ban taven", "bin tavin ucawa bin muhammad bin akav"), "name")
    assert row.score_contribution == pytest.approx(0.8889, abs=0.0005)
    assert row.method == "ofac_name_similarity"


def test_alias_uses_the_same_rule():
    t = _trace(id="al", search_fields="Name", search_fields_value="jon awyler",
               xml_entity_type="Individual", xml_entity_name="Robert Quillon",
               xml_listing=("Entity Type: Individual  Listed Name: Robert Quillon  "
                            "AKA: Awyler Jon  "))
    alias = _row(t, "alias")
    assert alias.score_contribution == pytest.approx(1.0, abs=0.0005)
    assert alias.method == "ofac_name_similarity"


def test_entity_mismatch_subtracts_thirty_on_the_trace():
    t = _trace(id="e", search_fields="Name", search_fields_value="adam brennan",
               xml_entity_type="Individual", xml_entity_name="adam brennan",
               xml_listing="Entity Type: Organization  Listed Name: adam brennan  ")
    assert _row(t, "entity_type").result == "mismatch"
    assert _row(t, "entity_type").score_contribution == pytest.approx(-0.30)


def test_entity_match_adds_nothing_on_the_trace():
    t = _trace(id="e2", search_fields="Name", search_fields_value="adam brennan",
               xml_entity_type="Individual", xml_entity_name="adam brennan",
               xml_listing="Entity Type: Individual  Listed Name: adam brennan  ")
    assert _row(t, "entity_type").result == "exact"
    assert _row(t, "entity_type").score_contribution == 0.0


def test_individual_vs_organization_case_now_below_threshold():
    """Live case 5: 1.00 + 0.05 + 0.02 + 0.01 - 0.30, DOB withheld -> 0.78."""
    t = _trace(id="c5", search_fields="Name, City, State, Country, DOB",
               search_fields_value="adam brennan | toronto | ontario | canada | 1984-06-12",
               xml_entity_type="Individual", xml_entity_name="adam brennan",
               xml_listing=("Entity Type: Organization  Listed Name: adam brennan  "
                            "City: toronto  State: ontario  Country: canada  DOB: 1984-06-12  "))
    assert t.deterministic_score == pytest.approx(0.78, abs=0.0005)
    assert t.deterministic_score < MATCH_THRESHOLD
