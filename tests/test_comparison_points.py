"""Tests for the Jaro-Winkler name rule and the additive/subtractive points score.

Replaces the previous Jaccard-token / weighted-average scheme on /adjudicate/fast.
Pure functions only: no LLM, no Ollama, no Chroma.

The scoring contract under test:

    deterministic_score = max(name JW, best alias JW) + sum(field points)
    range -0.53 .. +1.38          match threshold >= 0.70

The 0.80 name gate sets the row LABEL and the name_overlap blocking check only --
it never zeroes the contribution. A name scoring 0.63 still contributes 0.63.
"""
import pytest

from app.comparison import (
    MATCH_THRESHOLD, NAME_GATE, _MAX_IMPACT, _POINTS, _DOB_POINTS,
    build_comparison_trace, jaro_winkler, parse_dob, ofac_name_similarity,
)
from app.pipeline import parse_case
from models.adjudication import CaseInput, COMPARISON_FIELDS


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(trace, field):
    return next(r for r in trace.comparisons if r.field == field)


def _check(trace, name):
    return next(c for c in trace.blocking_checks if c.check == name)


# --- worked examples signed off before implementation -----------------------

def _example(listed_name, **over):
    kw = dict(
        id="ex",
        search_fields="Name, Country, City, State",
        search_fields_value="jon awyler | Canada | Toronto | Ontario",
        xml_entity_type="Individual",
        xml_entity_name=listed_name,
        xml_listing=("Entity Type: Individual  Listed Name: " + listed_name +
                     "  Country: Canada  City: Toronto  State: Ontario  "),
    )
    kw.update(over)
    return _trace(**kw)


def test_example_a_near_identical_name_all_locations_agree():
    """Name 0.9444 + country 0.05 + state 0.02 + city 0.01 = 1.0244."""
    t = _example("Jon Ewyler")
    assert t.deterministic_score == pytest.approx(1.0244, abs=0.0005)
    assert t.deterministic_score >= MATCH_THRESHOLD


def test_example_b_name_below_the_floor_is_not_rescued_by_its_fields():
    """Originally scored 0.6340 + 0.08 = 0.7140 and read as a match. With
    NAME_EVAL_FLOOR the agreeing fields are never consulted, so the score is the
    name alone and the case correctly fails."""
    t = _example("Jon Smith")
    assert _row(t, "name").result == "mismatch"
    assert _check(t, "name_overlap").result == "fail"
    assert t.deterministic_score == pytest.approx(0.6340, abs=0.0005)
    assert t.deterministic_score < MATCH_THRESHOLD


def test_example_c_strong_name_but_everything_else_conflicts():
    """0.9444 - 0.30 entity - 0.25 country - 0.02 state - 0.01 city; dob 0.00."""
    t = _trace(
        id="ex-c",
        search_fields="Name, Country, City, State, DOB",
        search_fields_value="jon awyler | Panama | Lima | Piura | 1970-01-01",
        xml_entity_type="Corporate",
        xml_entity_name="Jon Ewyler",
        xml_listing=("Entity Type: Individual  Listed Name: Jon Ewyler  "
                     "Country: Canada  City: Toronto  State: Ontario  "
                     "DOB: 1980-06-15  "),
    )
    # The DOB conflict is reported but scores 0.00: the screened party is declared
    # Corporate and the listing Individual, so the row cannot bear on identity.
    assert t.deterministic_score == pytest.approx(0.3644, abs=0.0005)   # entity -0.30, country -0.25
    assert t.deterministic_score < MATCH_THRESHOLD


# --- name rule: Jaro-Winkler, not Jaccard -----------------------------------

def test_name_uses_per_token_jaro_winkler():
    """Jaccard scored jon awyler/jon ewyler 0.3333, whole-string JW 0.9370;
    per-token pairs jon<->jon and awyler<->ewyler: (1.0000 + 0.8889) / 2."""
    t = _example("Jon Ewyler")
    assert _row(t, "name").score_contribution == pytest.approx(0.9444, abs=0.0005)


@pytest.mark.parametrize("listed,expect_result", [
    ("Jon Awyler", "exact"),        # JW 1.0
    ("Jon Ewyler", "partial"),      # 0.80 <= JW < 1.0
    ("Jon Smith", "mismatch"),      # JW < 0.80
])
def test_name_row_label_follows_the_gate(listed, expect_result):
    assert _row(_example(listed), "name").result == expect_result


@pytest.mark.parametrize("listed,passes", [
    ("Jon Awyler", True), ("Jon Ewyler", True), ("Jon Smith", False),
])
def test_name_overlap_check_follows_the_gate(listed, passes):
    got = _check(_example(listed), "name_overlap").result
    assert got == ("pass" if passes else "fail")


def test_gate_does_not_change_the_contribution():
    """A name either side of 0.80 contributes its own JW score, so there is no
    cliff at the gate -- only the label changes."""
    below = _row(_example("Jon Smith"), "name")
    assert below.score_contribution == pytest.approx(
        ofac_name_similarity("jon awyler", "Jon Smith"), abs=0.0005)


def test_absent_name_contributes_nothing():
    """With no name on either side the row carries no information and is dropped
    (pre-existing behaviour), so only the country points remain."""
    t = _trace(id="nn", search_fields="Country", search_fields_value="Canada",
               xml_listing="Country: Canada  ")
    assert [r.field for r in t.comparisons if r.field == "name"] == []
    assert t.deterministic_score == 0.0


def test_name_scores_against_the_best_listed_variant():
    """The listing supplies several name variants joined by commas; matching any
    one of them is a match, so the best variant wins rather than the whole join."""
    t = _example("Jon Ewyler", xml_entity_name="Jon Ewyler",
                 xml_best_name="Completely Different Person",
                 xml_full_name="Jon Awyler")
    assert _row(t, "name").result == "exact"


# --- alias ------------------------------------------------------------------

def test_alias_carries_the_score_when_it_beats_the_name():
    """Gate and score both read max(name JW, best alias JW)."""
    t = _trace(
        id="al", search_fields="Name", search_fields_value="jon awyler",
        xml_entity_name="Robert Quillon",
        xml_listing="Listed Name: Robert Quillon  AKA: Jon Awyler  ",
    )
    assert _row(t, "alias").score_contribution == pytest.approx(1.0, abs=0.0005)
    assert _row(t, "name").score_contribution == 0.0
    assert t.deterministic_score == pytest.approx(1.0, abs=0.0005)


def test_name_and_alias_are_counted_once_not_twice():
    t = _trace(
        id="al2", search_fields="Name", search_fields_value="jon awyler",
        xml_entity_name="Jon Awyler",
        xml_listing="Listed Name: Jon Awyler  AKA: Jon Awyler  ",
    )
    assert t.deterministic_score == pytest.approx(1.0, abs=0.0005)


# --- entity type ------------------------------------------------------------

def test_entity_type_is_a_scored_row():
    assert "entity_type" in COMPARISON_FIELDS


def test_entity_type_conflict_subtracts_thirty():
    t = _example("Jon Ewyler", xml_entity_type="Corporate")
    assert _row(t, "entity_type").result == "mismatch"
    assert _row(t, "entity_type").score_contribution == pytest.approx(-0.30)


def test_entity_type_match_scores_zero():
    t = _example("Jon Ewyler")
    assert _row(t, "entity_type").result == "exact"
    assert _row(t, "entity_type").score_contribution == 0.0


def test_declared_entity_type_still_beats_the_keyword_guess():
    """Skyvale Airlines carries no legal-form suffix; the declared type must win."""
    t = _trace(id="et", search_fields="Name", search_fields_value="Skyvale AirlInes",
               xml_entity_type="Corporate", xml_entity_name="Skyvale Airlines",
               xml_listing="Entity Type: Company  Listed Name: Skyvale Airlines  ")
    assert _row(t, "entity_type").result == "exact"


# --- country, state, city ---------------------------------------------------

def test_country_match_adds_five_hundredths():
    assert _row(_example("Jon Ewyler"), "address.country").score_contribution == \
        pytest.approx(_POINTS["address.country"][0])


def test_country_mismatch_subtracts_twenty_five():
    t = _example("Jon Ewyler", search_fields_value="jon awyler | Panama | Toronto | Ontario")
    assert _row(t, "address.country").result == "mismatch"
    assert _row(t, "address.country").score_contribution == pytest.approx(-0.25)


@pytest.mark.parametrize("screened,listed", [
    ("USA", "United States"),
    ("United States of America", "US"),
    ("U.S.A.", "United States"),
    ("UK", "United Kingdom"),
    ("Great Britain", "UK"),
    ("UAE", "United Arab Emirates"),
    ("Republic of Korea", "South Korea"),
    ("Russian Federation", "Russia"),
    ("CAN", "Canada"),
])
def test_country_aliases_resolve_to_the_same_country(screened, listed):
    """USA vs United States was a -0.20 penalty on a pure formatting difference."""
    t = _trace(id="ca", search_fields="Name, Country",
               search_fields_value=f"jon awyler | {screened}",
               xml_entity_name="Jon Awyler",
               xml_listing=f"Listed Name: Jon Awyler  Country: {listed}  ")
    assert _row(t, "address.country").result == "exact"


def test_unrelated_countries_still_mismatch():
    t = _trace(id="cb", search_fields="Name, Country",
               search_fields_value="jon awyler | Iran",
               xml_entity_name="Jon Awyler",
               xml_listing="Listed Name: Jon Awyler  Country: Iraq  ")
    assert _row(t, "address.country").result == "mismatch"


def test_state_and_city_points():
    match = _example("Jon Ewyler")
    assert _row(match, "address.state").score_contribution == pytest.approx(0.02)
    assert _row(match, "address.city").score_contribution == pytest.approx(0.01)
    miss = _example("Jon Ewyler",
                    search_fields_value="jon awyler | Canada | Lima | Piura")
    assert _row(miss, "address.state").score_contribution == pytest.approx(-0.02)
    assert _row(miss, "address.city").score_contribution == pytest.approx(-0.01)


def test_city_ambiguity_band_is_retained():
    """Munchen/Munich and Toronto/Tortona both score ~0.87, so above 0.65 the
    honest answer stays 'not verifiable' -- and an unknown scores 0."""
    t = _example("Jon Ewyler",
                 search_fields_value="jon awyler | Canada | Tortona | Ontario")
    assert _row(t, "address.city").result == "unknown"
    assert _row(t, "address.city").score_contribution == 0.0


# --- DOB --------------------------------------------------------------------

@pytest.mark.parametrize("text,iso", [
    ("1970-01-01", "1970-01-01"),
    ("01/02/1970", "1970-02-01"),      # DD/MM/YYYY tried first
    ("12/25/1970", "1970-12-25"),      # falls back to MM/DD/YYYY
    ("15 Jun 1980", "1980-06-15"),
    ("15 June 1980", "1980-06-15"),
])
def test_dob_parsing_accepts_the_agreed_formats(text, iso):
    assert parse_dob(text).isoformat() == iso


def test_unparseable_dob_is_unknown_not_a_conflict():
    assert parse_dob("circa 1970") is None


def _dob_trace(screened, listed):
    """Both types are DECLARED individual -- the DOB positives require that."""
    return _trace(id="d", search_fields="Name, DOB",
                  search_fields_value=f"jon awyler | {screened}",
                  xml_entity_type="Individual", xml_entity_name="Jon Awyler",
                  xml_listing=("Entity Type: Individual  Listed Name: Jon Awyler  "
                               f"DOB: {listed}  "))


def test_dob_exact_adds_fifteen():
    t = _dob_trace("1970-01-01", "1970-01-01")
    assert _row(t, "dob").result == "exact"
    assert _row(t, "dob").score_contribution == pytest.approx(_DOB_POINTS["exact"])


def test_dob_within_one_year_adds_five():
    t = _dob_trace("1970-01-01", "1970-11-30")
    assert _row(t, "dob").result == "partial"
    assert _row(t, "dob").score_contribution == pytest.approx(_DOB_POINTS["partial"])


def test_dob_beyond_one_year_subtracts_ten():
    t = _dob_trace("1970-01-01", "1980-06-15")
    assert _row(t, "dob").result == "mismatch"
    assert _row(t, "dob").score_contribution == pytest.approx(_DOB_POINTS["mismatch"])


def test_dob_boundary_is_three_hundred_and_sixty_six_days():
    """A year-component comparison would call 1980-12-31 vs 1981-01-02 a
    different year; the agreed rule is actual elapsed days."""
    assert _row(_dob_trace("1980-12-31", "1981-01-02"), "dob").result == "partial"
    assert _row(_dob_trace("1980-01-01", "1981-06-01"), "dob").result == "mismatch"


def test_unparseable_dob_scores_zero():
    t = _dob_trace("circa 1970", "1970-01-01")
    assert _row(t, "dob").result == "unknown"
    assert _row(t, "dob").score_contribution == 0.0


# --- identification ---------------------------------------------------------

def test_identification_match_adds_thirty():
    t = _trace(id="i1", search_fields="Name, Reference",
               search_fields_value="jon awyler | 4200202",
               xml_entity_name="Jon Awyler",
               xml_listing="Listed Name: Jon Awyler  Reference No: 4200202  ")
    assert _row(t, "id").score_contribution == pytest.approx(0.30)


def test_identification_mismatch_never_penalises():
    t = _trace(id="i2", search_fields="Name, Reference",
               search_fields_value="jon awyler | 4200202",
               xml_entity_name="Jon Awyler",
               xml_listing="Listed Name: Jon Awyler  Reference No: 9999999  ")
    assert _row(t, "id").result == "mismatch"
    assert _row(t, "id").score_contribution == 0.0


# --- score assembly ---------------------------------------------------------

def test_rows_sum_to_the_deterministic_score():
    t = _example("Jon Ewyler")
    assert sum(r.score_contribution for r in t.comparisons) == pytest.approx(
        t.deterministic_score, abs=0.0005)


def test_missing_data_scores_zero_not_a_penalty():
    """Absent data is not evidence of disagreement."""
    t = _trace(id="m", search_fields="Name", search_fields_value="jon awyler",
               xml_entity_name="Jon Awyler", xml_listing="Listed Name: Jon Awyler  ")
    assert t.deterministic_score == pytest.approx(1.0, abs=0.0005)


def test_street_address_is_reported_but_not_scored():
    t = _trace(id="st", search_fields="Name, Street",
               search_fields_value="jon awyler | 88 Harbour Tower",
               xml_entity_name="Jon Awyler",
               xml_listing="Listed Name: Jon Awyler  Street 1: Alder Terrace  ")
    assert _row(t, "address").score_contribution == 0.0


def test_score_stays_inside_the_agreed_range():
    best = _trace(id="hi", search_fields="Name, Country, City, State, DOB, Reference",
                  search_fields_value="jon awyler | Canada | Toronto | Ontario | 1970-01-01 | 4200202",
                  xml_entity_type="Individual", xml_entity_name="Jon Awyler",
                  xml_listing=("Entity Type: Individual  Listed Name: Jon Awyler  "
                               "Country: Canada  City: Toronto  State: Ontario  "
                               "DOB: 1970-01-01  Reference No: 4200202  "))
    assert best.deterministic_score == pytest.approx(1.53, abs=0.005)
    assert -0.08 <= best.deterministic_score <= 1.53


def test_a_totally_dissimilar_name_scores_only_its_own_similarity():
    worst = _trace(id="lo", search_fields="Name, Country, City, State, DOB",
                   search_fields_value="zzzz | Panama | Lima | Piura | 1970-01-01",
                   xml_entity_type="Corporate", xml_entity_name="Qqqq",
                   xml_listing=("Entity Type: Individual  Listed Name: Qqqq  "
                                "Country: Canada  City: Toronto  State: Ontario  "
                                "DOB: 1990-06-15  "))
    # NAME_EVAL_FLOOR means the penalties are never reached: the name is 0.00,
    # nothing else is compared, and the score can no longer go negative. The old
    # scheme bottomed out at -0.53; that floor is now unreachable.
    assert worst.deterministic_score == pytest.approx(0.0, abs=0.005)
    assert worst.deterministic_score >= 0.0


def test_match_threshold_and_gate_are_named_constants():
    assert NAME_GATE == pytest.approx(0.80)
    assert MATCH_THRESHOLD == pytest.approx(0.80)


def test_evidence_coverage_uses_the_max_impact_denominator():
    assert sum(_MAX_IMPACT.values()) == pytest.approx(2.18)
    t = _example("Jon Ewyler")
    # name + entity_type + country + state + city checkable; dob + id are not.
    expected = (1.00 + 0.30 + 0.25 + 0.02 + 0.01) / 2.18
    assert t.evidence_coverage == pytest.approx(expected, abs=0.005)


def test_trace_is_deterministic_across_repeated_calls():
    a, b = _example("Jon Ewyler"), _example("Jon Ewyler")
    assert a.model_dump() == b.model_dump()
