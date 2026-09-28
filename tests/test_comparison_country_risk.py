"""Tests for the country mismatch penalty and the high-risk country bonus.

  Country mismatch       -0.25   (was -0.20; a match stays +0.05)
  High-risk country      +0.15   when the SCREENED (our side) country is on the
                                 high-risk third country list; 0.00 otherwise
  Coverage denominator    2.18   (country 0.25; the bonus is not coverage)

The bonus follows the name floor like every other field, and is never listed as
an agreeing or differing field for the LLM.

Pure functions only for the comparison tests: no LLM, no Ollama, no Chroma.
"""
import pytest

from app.comparison import (
    HIGH_RISK_COUNTRIES, MATCH_THRESHOLD, _MAX_IMPACT, _POINTS, build_comparison_trace,
    format_comparison_trace, high_risk_country,
)
from app.config import Settings
from app.pipeline import parse_case
from app.pipeline_merged import adjudicate_merged
from models.adjudication import CaseInput


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(trace, field):
    return next((r for r in trace.comparisons if r.field == field), None)


def _pair(screened_country, listed_country=None, name="jon awyler", listed_name="Jon Awyler"):
    listing = f"Listed Name: {listed_name}  "
    if listed_country:
        listing += f"Country: {listed_country}  "
    return _trace(id="c", search_fields="Name, Country",
                  search_fields_value=f"{name} | {screened_country}",
                  xml_entity_name=listed_name, xml_listing=listing)


# --- point values --------------------------------------------------------------

def test_country_points_and_high_risk_bonus():
    assert _POINTS["address.country"] == (pytest.approx(0.05), pytest.approx(-0.25))
    assert _POINTS["country_risk"] == (pytest.approx(0.15), pytest.approx(0.00))


def test_coverage_counts_country_at_025_and_not_the_bonus():
    assert _MAX_IMPACT["address.country"] == pytest.approx(0.25)
    assert "country_risk" not in _MAX_IMPACT
    assert sum(_MAX_IMPACT.values()) == pytest.approx(2.18)


# --- the list ---------------------------------------------------------------------

LIST_NAMES = [
    "Afghanistan", "Algeria", "Angola", "Bolivia", "British Virgin Islands", "Cameroon",
    "Côte d’Ivoire", "Democratic People's Republic of Korea (DPRK)",
    "Democratic Republic of the Congo", "Haiti", "Iran", "Kenya", "Laos", "Lebanon",
    "Monaco", "Myanmar", "Namibia", "Nepal", "Russian Federation", "South Sudan", "Syria",
    "Trinidad and Tobago", "Vanuatu", "Venezuela", "Vietnam", "Yemen",
]


@pytest.mark.parametrize("name", LIST_NAMES)
def test_every_list_country_is_recognised(name):
    assert high_risk_country(name) == name
    assert high_risk_country(name.upper()) == name


def test_the_list_has_exactly_the_given_countries():
    assert sorted(set(HIGH_RISK_COUNTRIES.values())) == sorted(LIST_NAMES)


@pytest.mark.parametrize("variant, listed", [
    ("BVI", "British Virgin Islands"),
    ("Virgin Islands (British)", "British Virgin Islands"),
    ("Cote d'Ivoire", "Côte d’Ivoire"),
    ("COTE D'IVOIRE", "Côte d’Ivoire"),
    ("Ivory Coast", "Côte d’Ivoire"),
    ("North Korea", "Democratic People's Republic of Korea (DPRK)"),
    ("DPRK", "Democratic People's Republic of Korea (DPRK)"),
    ("Korea DPR", "Democratic People's Republic of Korea (DPRK)"),
    ("Korea, Democratic People's Republic of", "Democratic People's Republic of Korea (DPRK)"),
    ("DRC", "Democratic Republic of the Congo"),
    ("DR Congo", "Democratic Republic of the Congo"),
    ("Congo (Kinshasa)", "Democratic Republic of the Congo"),
    ("Lao PDR", "Laos"),
    ("Lao People's Democratic Republic", "Laos"),
    ("Burma", "Myanmar"),
    ("Russia", "Russian Federation"),
    ("Islamic Republic of Iran", "Iran"),
    ("Syrian Arab Republic", "Syria"),
    ("Bolivarian Republic of Venezuela", "Venezuela"),
    ("Plurinational State of Bolivia", "Bolivia"),
    ("Viet Nam", "Vietnam"),
])
def test_accepted_spellings(variant, listed):
    assert high_risk_country(variant) == listed


@pytest.mark.parametrize("country", [
    "South Korea", "Korea Republic Of", "Republic of Korea", "Republic of the Congo",
    "Congo", "Sudan", "Canada", "United States", "Hong Kong", "Niger", "Nigeria",
    "IR", "RU", "KP", "AF", "", None,
])
def test_not_on_the_list(country):
    assert high_risk_country(country) is None


# --- scoring ----------------------------------------------------------------------

def test_high_risk_screened_country_adds_fifteen():
    t = _pair("Iran")
    row = _row(t, "country_risk")
    assert row.result == "exact"
    assert row.score_contribution == pytest.approx(0.15)
    assert row.input_value == "Iran"
    # name 1.00 + high-risk 0.15; the listing has no country
    assert t.deterministic_score == pytest.approx(1.15, abs=0.0005)


def test_country_off_the_list_adds_nothing_and_never_penalises():
    t = _pair("Canada")
    row = _row(t, "country_risk")
    assert row.result == "mismatch"
    assert row.score_contribution == 0.0
    assert t.deterministic_score == pytest.approx(1.00, abs=0.0005)


def test_no_screened_country_emits_no_row():
    t = _trace(id="c", search_fields="Name", search_fields_value="jon awyler",
               xml_entity_name="Jon Awyler", xml_listing="Listed Name: Jon Awyler  Country: Iran  ")
    assert _row(t, "country_risk") is None


def test_only_our_side_decides_the_bonus():
    """A high-risk country on the LISTING side alone earns nothing."""
    t = _pair("Canada", listed_country="Iran")
    assert _row(t, "country_risk").score_contribution == 0.0
    assert _row(t, "address.country").score_contribution == pytest.approx(-0.25)


def test_identical_name_different_country_is_now_below_threshold():
    t = _pair("Canada", listed_country="Nepal")
    assert t.deterministic_score == pytest.approx(0.75, abs=0.0005)
    assert t.deterministic_score < MATCH_THRESHOLD


def test_high_risk_mismatch_combines_both_rules():
    t = _pair("Iran", listed_country="Canada")
    # 1.00 - 0.25 country + 0.15 high-risk
    assert t.deterministic_score == pytest.approx(0.90, abs=0.0005)


def test_high_risk_match_combines_both_rules():
    t = _pair("Iran", listed_country="Iran")
    # 1.00 + 0.05 country + 0.15 high-risk
    assert t.deterministic_score == pytest.approx(1.20, abs=0.0005)


def test_best_possible_score_is_one_point_six_eight():
    t = _trace(id="hi", search_fields="Name, Country, City, State, DOB, Reference",
               search_fields_value="jon awyler | iran | tehran | tehran | 1970-01-01 | 4200202",
               xml_entity_type="Individual", xml_entity_name="Jon Awyler",
               xml_listing=("Entity Type: Individual  Listed Name: Jon Awyler  "
                            "Country: iran  City: tehran  State: tehran  "
                            "DOB: 1970-01-01  Reference No.: 4200202  "))
    assert t.deterministic_score == pytest.approx(1.68, abs=0.005)


# --- the name floor ---------------------------------------------------------------

def test_no_bonus_below_the_name_floor():
    t = _pair("Iran", name="nawoon idrafiy", listed_name="Maya Sharma")
    row = _row(t, "country_risk")
    assert row.method == "not_evaluated"
    assert row.score_contribution == 0.0


def test_weak_name_from_a_high_risk_country_can_reach_the_threshold():
    """By decision: the bonus applies from the 0.65 floor up, so a name labelled a
    mismatch (0.65-0.79) can reach MATCH on the bonus alone."""
    t = _pair("Iran", name="maya sharma", listed_name="Mary Stewart")   # name 0.7554
    name = _row(t, "name").score_contribution
    assert 0.65 <= name < 0.80
    assert t.deterministic_score == pytest.approx(name + 0.15, abs=0.0005)


# --- coverage, trace text, LLM field lists ------------------------------------

def test_the_bonus_does_not_count_as_coverage():
    with_risk, without = _pair("Iran"), _pair("Canada")
    assert with_risk.evidence_coverage == without.evidence_coverage


def test_trace_text_shows_the_row_and_new_range():
    text = format_comparison_trace(_pair("Iran"))
    assert "country_risk: EXACT" in text
    assert "range 0.00..+1.68" in text


class _FakeLLM:
    def __init__(self, outputs):
        self._outputs, self.calls = list(outputs), 0

    def chat_json(self, system, user, schema, think=None):
        payload = self._outputs[self.calls]
        self.calls += 1
        return schema.model_validate(payload)


class _FakeStore:
    def query(self, text, k, where=None):
        return []


@pytest.mark.parametrize("country", ["Iran", "Canada"])
def test_country_risk_is_never_an_agreeing_or_differing_field(country):
    case = CaseInput(id="R1", search_fields="Name, Country",
                     search_fields_value=f"jon awyler | {country}",
                     xml_entity_name="Jon Awyler", xml_listing="Listed Name: Jon Awyler  ")
    llm = _FakeLLM([
        {"match": {"level": "Low", "is_match": True, "rationale": "m"},
         "risk": {"category": "PEP", "level": "Medium", "rationale": "r"}},
        {"disposition": "REVIEW", "confidence": 0.5, "cited_case_ids": [], "rationale": "x"},
    ])
    res = adjudicate_merged(case, llm=llm, store=_FakeStore(), settings=Settings(_env_file=None))
    assert any(r.field == "country_risk" for r in res.comparison_trace.comparisons)
    assert "country_risk" not in res.match_quality.agreeing_fields
    assert "country_risk" not in res.match_quality.differing_fields
