"""Tests for the three approved changes on top of the points score:

  1. NAME_EVAL_FLOOR (0.65) -- below it, NO other field is evaluated. The name
     score still stands; every other row is emitted marked not_evaluated so an
     auditor can see why nothing else was compared.
  2. MATCH_THRESHOLD raised 0.70 -> 0.80.
  3. DOB positives (+0.15 / +0.05) apply ONLY when BOTH sides are confirmed
     individuals. Where either side is an entity -- or its type is unknown --
     only the -0.10 conflict penalty applies.

Pure functions only: no LLM, no Ollama, no Chroma.
"""
import pytest

from app.comparison import (
    MATCH_THRESHOLD, NAME_EVAL_FLOOR, _DOB_POINTS, build_comparison_trace,
    jaro_winkler, per_token_jaro_winkler,
)
from app.pipeline import parse_case
from models.adjudication import CaseInput, COMPARISON_FIELDS


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(trace, field):
    return next((r for r in trace.comparisons if r.field == field), None)


def _full(listed, screened="jon awyler", a_type="Individual", b_type="Individual",
          a_dob="1985-04-12", b_dob="1985-04-12"):
    return _trace(
        id="f", search_fields="Name, City, State, Country, DOB",
        search_fields_value=f"{screened} | toronto | ontario | canada | {a_dob}",
        xml_entity_type=a_type, xml_entity_name=listed,
        xml_listing=(f"Entity Type: {b_type}  Listed Name: {listed}  City: toronto  "
                     f"State: ontario  Country: canada  DOB: {b_dob}  "))


# --- constants --------------------------------------------------------------

def test_the_three_thresholds_are_named_and_distinct():
    assert NAME_EVAL_FLOOR == pytest.approx(0.65)
    assert MATCH_THRESHOLD == pytest.approx(0.80)


# --- 1. the 0.65 evaluation floor -------------------------------------------

def test_below_the_floor_no_other_field_is_evaluated():
    """jon awyler vs Jon Smith scores 0.6340 -- below 0.65, so country/city/
    state/DOB are never compared even though every one of them agrees."""
    t = _full("Jon Smith")
    assert _row(t, "name").result == "mismatch"
    for field in ("entity_type", "dob", "address.city", "address.state", "address.country"):
        row = _row(t, field)
        assert row is not None, f"{field} row must still be emitted for audit"
        assert row.result == "unknown"
        assert row.score_contribution == 0.0
        assert row.method == "not_evaluated"
        assert "below" in row.notes.lower()


def test_below_the_floor_the_score_is_the_name_score_alone():
    t = _full("Jon Smith")
    assert t.deterministic_score == pytest.approx(
        per_token_jaro_winkler("jon awyler", "Jon Smith"), abs=0.0005)
    assert t.deterministic_score < MATCH_THRESHOLD


def test_below_the_floor_agreeing_fields_cannot_rescue_the_case():
    """The defect this change fixes: city+state+country+DOB all agreeing used to
    add +0.23 on top of a name the system had already called a mismatch."""
    t = _full("Jon Smith")
    assert t.deterministic_score == pytest.approx(0.5000, abs=0.0005)   # not 0.7300


def test_at_the_floor_fields_are_evaluated():
    """'less than 0.65' skips; exactly 0.65 and above evaluates."""
    t = _full("Jon Ewyler")                       # JW 0.9370
    assert _row(t, "address.country").result == "exact"
    assert _row(t, "address.country").score_contribution == pytest.approx(0.05)


def test_a_strong_alias_keeps_field_evaluation_alive():
    """The floor reads max(name, alias), so an alias above it still opens the
    rest of the comparison even when the primary name is far below."""
    t = _trace(id="al", search_fields="Name, Country",
               search_fields_value="jon awyler | canada",
               xml_entity_type="Individual", xml_entity_name="Robert Quillon",
               xml_listing=("Entity Type: Individual  Listed Name: Robert Quillon  "
                            "AKA: Jon Awyler  Country: canada  "))
    assert _row(t, "alias").score_contribution == pytest.approx(1.0, abs=0.0005)
    assert _row(t, "address.country").result == "exact"


def test_blocking_checks_report_unknown_when_evaluation_was_skipped():
    t = _full("Jon Smith")
    by = {c.check: c for c in t.blocking_checks}
    assert by["name_overlap"].result == "fail"
    for check in ("country_overlap", "dob_conflict", "entity_type_conflict"):
        assert by[check].result == "unknown"


def test_coverage_reflects_that_only_the_name_was_assessed():
    t = _full("Jon Smith")
    assert t.evidence_coverage == pytest.approx(1.00 / 2.03, abs=0.005)


# --- 2. the 0.80 match threshold --------------------------------------------

def test_threshold_is_now_eighty():
    """0.7140 used to read as a match; it no longer does."""
    strong = _full("Jon Ewyler")            # matching DOB -> 1.1744
    assert strong.deterministic_score == pytest.approx(1.1744, abs=0.0005)
    assert strong.deterministic_score >= MATCH_THRESHOLD
    weak = _full("Jon Smith")
    assert weak.deterministic_score < MATCH_THRESHOLD


def test_a_dob_conflict_now_falls_below_the_threshold():
    """At the revised -0.30 a 23-year DOB gap drags an otherwise perfect case
    under 0.80; at -0.10 it did not."""
    t = _full("Jon Ewyler", a_dob="1985-04-12", b_dob="1962-09-21")
    assert t.deterministic_score == pytest.approx(0.7244, abs=0.0005)
    assert t.deterministic_score < MATCH_THRESHOLD


# --- 3. DOB positives require two confirmed individuals ---------------------

def test_dob_positives_apply_between_two_individuals():
    t = _full("Jon Awyler", a_type="Individual", b_type="Individual")
    assert _row(t, "dob").score_contribution == pytest.approx(_DOB_POINTS["exact"])


def test_dob_earns_nothing_when_the_listing_is_an_entity():
    """A company has no meaningful date of birth, so a matching one earns no
    credit -- but see the next test: a conflict is still evidence against."""
    t = _full("Jon Awyler", b_type="Organization")
    assert _row(t, "dob").result == "exact"
    assert _row(t, "dob").score_contribution == 0.0


def test_dob_earns_nothing_when_the_screened_party_is_an_entity():
    t = _full("Jon Awyler", a_type="Corporate")
    assert _row(t, "dob").score_contribution == 0.0


def test_dob_within_a_year_does_not_touch_an_entity_pair():
    """DOB scores only between two declared individuals -- the near-miss penalty
    is withheld from a mixed pair exactly as the exact-date credit is."""
    t = _full("Jon Awyler", b_type="Organization",
              a_dob="1985-04-12", b_dob="1985-11-30")
    assert _row(t, "dob").result == "partial"
    assert _row(t, "dob").score_contribution == 0.0


def test_dob_conflict_does_not_penalise_an_entity():
    """Superseded rule: DOB now has no effect at all unless both sides are
    declared individuals. The conflict is still reported, it just scores 0.00."""
    t = _full("Jon Awyler", b_type="Organization",
              a_dob="1985-04-12", b_dob="1962-09-21")
    assert _row(t, "dob").result == "mismatch"
    assert _row(t, "dob").score_contribution == 0.0


def test_unknown_entity_type_earns_no_dob_credit():
    """Conservative: an unverified type never earns credit. Neither side declares
    a type here and neither name carries a company marker."""
    t = _trace(id="u", search_fields="Name, DOB",
               search_fields_value="jon awyler | 1985-04-12",
               xml_entity_name="Jon Awyler",
               xml_listing="Listed Name: Jon Awyler  DOB: 1985-04-12  ")
    assert _row(t, "dob").result == "exact"
    assert _row(t, "dob").score_contribution == 0.0


def test_entity_pair_still_earns_no_dob_credit():
    t = _full("Jon Awyler", a_type="Corporate", b_type="Organization")
    assert _row(t, "dob").score_contribution == 0.0


# --- the live case this was meant to fix ------------------------------------

def test_known_regression_live_case_11_reads_as_a_match_again():
    """KNOWN REGRESSION, accepted when per-token V2 was adopted.

    nawoon idrafiy vs rafiy farvi. Whole-string JW scored the name 0.6316, below
    the 0.65 floor, so no field was consulted. Per-token pairs idrafiy<->rafiy
    strongly and scores the name 0.6802 -- just over the floor -- so city,
    country and DOB are evaluated again and add +0.21, reaching 0.8902. The
    engine's LLM stage CLEARs this case; the deterministic score overstates it.
    This test pins the current behaviour so any future fix is deliberate."""
    t = _trace(id="c11", search_fields="Name, City, Country, DOB",
               search_fields_value="nawoon idrafiy | dubai | united arab emirates | 1965-05-14",
               xml_entity_type="Individual", xml_entity_name="rafiy farvi",
               xml_listing=("Entity Type: Individual  Listed Name: rafiy farvi  "
                            "City: dubai  Country: united arab emirates  DOB: 1965-05-14  "))
    assert t.deterministic_score == pytest.approx(0.8902, abs=0.0005)
    assert t.deterministic_score >= MATCH_THRESHOLD


def test_rows_still_sum_to_the_score_when_evaluation_is_skipped():
    t = _full("Jon Smith")
    assert sum(r.score_contribution for r in t.comparisons) == pytest.approx(
        t.deterministic_score, abs=0.0005)


def test_every_canonical_row_is_still_emitted_below_the_floor():
    t = _full("Jon Smith")
    present = {r.field for r in t.comparisons}
    for field in ("name", "entity_type", "dob", "address.city",
                  "address.state", "address.country"):
        assert field in present, f"{field} must remain visible in the trace"
    assert set(present) <= set(COMPARISON_FIELDS)
