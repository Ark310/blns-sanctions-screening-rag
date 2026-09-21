"""Tests for the revised DOB and Identification point values.

  DOB exact        +0.15   (unchanged, still requires two declared individuals)
  DOB <= 366 days  -0.05   (was +0.05 -- a near-miss date is now weak evidence
                            AGAINST identity, and being negative it applies
                            unconditionally, entity pairs included)
  DOB >  366 days  -0.30   (was -0.10)
  Identification   +0.30   (was +0.15; a mismatch still never penalises)

Pure functions only: no LLM, no Ollama, no Chroma.
"""
import pytest

from app.comparison import (
    MATCH_THRESHOLD, _DOB_POINTS, _MAX_IMPACT, _POINTS, build_comparison_trace,
)
from app.pipeline import parse_case
from models.adjudication import CaseInput


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(trace, field):
    return next((r for r in trace.comparisons if r.field == field), None)


def _dob(screened, listed, a_type="Individual", b_type="Individual"):
    return _trace(id="d", search_fields="Name, DOB",
                  search_fields_value=f"jon awyler | {screened}",
                  xml_entity_type=a_type, xml_entity_name="Jon Awyler",
                  xml_listing=(f"Entity Type: {b_type}  Listed Name: Jon Awyler  "
                               f"DOB: {listed}  "))


def _ident(screened, listed):
    return _trace(id="i", search_fields="Name, Reference",
                  search_fields_value=f"jon awyler | {screened}",
                  xml_entity_type="Individual", xml_entity_name="Jon Awyler",
                  xml_listing=("Entity Type: Individual  Listed Name: Jon Awyler  "
                               f"Reference No.: {listed}  "))


# --- the three revised values ----------------------------------------------

def test_the_revised_point_values():
    assert _DOB_POINTS["exact"] == pytest.approx(0.15)
    assert _DOB_POINTS["partial"] == pytest.approx(-0.05)
    assert _DOB_POINTS["mismatch"] == pytest.approx(-0.30)
    assert _POINTS["id"] == (pytest.approx(0.30), pytest.approx(0.00))


def test_dob_within_a_year_now_subtracts():
    """Two dates a few months apart are DIFFERENT dates -- weak evidence against
    identity, not for it."""
    t = _dob("1970-01-01", "1970-11-30")
    assert _row(t, "dob").result == "partial"
    assert _row(t, "dob").score_contribution == pytest.approx(-0.05)


def test_dob_beyond_a_year_now_subtracts_thirty():
    t = _dob("1970-01-01", "1980-06-15")
    assert _row(t, "dob").result == "mismatch"
    assert _row(t, "dob").score_contribution == pytest.approx(-0.30)


def test_dob_exact_still_adds_fifteen():
    t = _dob("1970-01-01", "1970-01-01")
    assert _row(t, "dob").score_contribution == pytest.approx(0.15)


def test_identification_match_now_adds_thirty():
    t = _ident("4200202", "4200202")
    assert _row(t, "id").result == "exact"
    assert _row(t, "id").score_contribution == pytest.approx(0.30)


def test_identification_mismatch_still_never_penalises():
    t = _ident("4200202", "9999999")
    assert _row(t, "id").result == "mismatch"
    assert _row(t, "id").score_contribution == 0.0


# --- interaction with the two-declared-individuals rule ---------------------

def test_dob_exact_is_still_withheld_from_an_entity_pair():
    """The positive still needs two declared individuals."""
    t = _dob("1970-01-01", "1970-01-01", b_type="Organization")
    assert _row(t, "dob").result == "exact"
    assert _row(t, "dob").score_contribution == 0.0


def test_dob_within_a_year_now_applies_to_an_entity_too():
    """It became a negative, and negatives are unconditional. Previously an
    entity pair scored 0.00 here."""
    t = _dob("1970-01-01", "1970-11-30", b_type="Organization")
    assert _row(t, "dob").score_contribution == pytest.approx(-0.05)


def test_dob_conflict_still_penalises_an_entity_at_the_new_value():
    t = _dob("1970-01-01", "1980-06-15", b_type="Organization")
    assert _row(t, "dob").score_contribution == pytest.approx(-0.30)


# --- derived figures --------------------------------------------------------

def test_max_impact_tracks_the_new_magnitudes():
    """Coverage would misreport if its denominator did not follow the points."""
    assert _MAX_IMPACT["dob"] == pytest.approx(0.30)
    assert _MAX_IMPACT["id"] == pytest.approx(0.30)
    assert sum(_MAX_IMPACT.values()) == pytest.approx(2.03)


def test_best_possible_score_is_now_one_point_five_three():
    best = _trace(id="hi", search_fields="Name, Country, City, State, DOB, Reference",
                  search_fields_value=("jon awyler | canada | toronto | ontario | "
                                       "1970-01-01 | 4200202"),
                  xml_entity_type="Individual", xml_entity_name="Jon Awyler",
                  xml_listing=("Entity Type: Individual  Listed Name: Jon Awyler  "
                               "Country: canada  City: toronto  State: ontario  "
                               "DOB: 1970-01-01  Reference No.: 4200202  "))
    assert best.deterministic_score == pytest.approx(1.53, abs=0.005)


def test_the_score_can_go_negative_again():
    """Penalties now total -0.73, so a name only just clearing the 0.65 floor can
    finish below zero. Under the previous values the minimum was 0.00."""
    t = _trace(id="neg", search_fields="Name, Country, City, State, DOB",
               search_fields_value="jon awyler | panama | lima | piura | 1970-01-01",
               xml_entity_type="Corporate", xml_entity_name="jon ewyler",
               xml_listing=("Entity Type: Individual  Listed Name: jon ewyler  "
                            "Country: canada  City: toronto  State: ontario  "
                            "DOB: 1990-06-15  "))
    # name 0.9370 - 0.20 entity - 0.20 country - 0.02 state - 0.01 city - 0.30 dob
    assert t.deterministic_score == pytest.approx(0.2070, abs=0.005)


# --- the live case this closes ---------------------------------------------

def test_live_case_3_dob_conflict_no_longer_reads_as_a_match():
    """Same name and geography, DOB 23 years apart. At -0.10 this scored 0.98 and
    read as a match; at -0.30 it falls to 0.78, below the 0.80 threshold."""
    t = _trace(id="c3", search_fields="Name, City, State, Country, DOB",
               search_fields_value="jon awyler | toronto | ontario | canada | 1985-04-12",
               xml_entity_type="Individual", xml_entity_name="jon awyler",
               xml_listing=("Entity Type: Individual  Listed Name: jon awyler  "
                            "City: toronto  State: ontario  Country: canada  "
                            "DOB: 1962-09-21  "))
    assert t.deterministic_score == pytest.approx(0.78, abs=0.005)
    assert t.deterministic_score < MATCH_THRESHOLD


def test_rows_still_sum_to_the_score():
    t = _dob("1970-01-01", "1980-06-15")
    assert sum(r.score_contribution for r in t.comparisons) == pytest.approx(
        t.deterministic_score, abs=0.0005)
