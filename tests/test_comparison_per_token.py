"""Tests for per-token Jaro-Winkler (V2).

SUPERSEDED on the name and alias rows by ofac_name_similarity (see
test_comparison_ofac_name.py). The function itself is still defined and its unit
tests below still hold; the trace-level tests now pin the OFAC-style behaviour.


Each token of the shorter name is paired greedily, one-to-one, with its best
counterpart in the longer name; the matched similarities are summed and divided
by the LONGER token count. Word order is irrelevant, and tokens one side simply
does not have drag the score down -- so a person does not match their own company.

Pure functions only: no LLM, no Ollama, no Chroma.
"""
import pytest

from app.comparison import (
    MATCH_THRESHOLD, NAME_EVAL_FLOOR, build_comparison_trace, per_token_jaro_winkler,
)
from app.pipeline import parse_case
from models.adjudication import CaseInput


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _name(screened, listed):
    t = _trace(id="n", search_fields="Name", search_fields_value=screened,
               xml_entity_type="Individual", xml_entity_name=listed,
               xml_listing=f"Entity Type: Individual  Listed Name: {listed}  ")
    return next(r for r in t.comparisons if r.field == "name"), t


# --- the function -----------------------------------------------------------

@pytest.mark.parametrize("a,b,expected", [
    ("ocawa ban taven", "bin taven ocawa", 0.9296),
    ("jon awyler", "Awyler Jon", 1.0000),
    ("jon awyler", "jon ewyler", 0.9444),
    ("nawoon idrafiy", "naun idrafiy", 0.8875),
    ("rafiy farvi", "rafiy farvi trading llc", 0.5000),
    ("jon awyler", "jon smith", 0.5000),
])
def test_per_token_values(a, b, expected):
    assert per_token_jaro_winkler(a, b) == pytest.approx(expected, abs=0.0005)


def test_word_order_is_irrelevant():
    assert per_token_jaro_winkler("jon awyler", "awyler jon") == pytest.approx(1.0)


def test_symmetric():
    assert per_token_jaro_winkler("ocawa ban taven", "bin taven ocawa") == pytest.approx(
        per_token_jaro_winkler("bin taven ocawa", "ocawa ban taven"))


def test_each_listed_token_is_used_once():
    """'jon jon' must not score 1.0 against 'jon smith' by reusing one token."""
    assert per_token_jaro_winkler("jon jon", "jon smith") < 1.0


def test_empty_side_scores_zero():
    assert per_token_jaro_winkler("", "jon") == 0.0
    assert per_token_jaro_winkler("jon", "") == 0.0


# --- on the name row --------------------------------------------------------

def test_surname_first_listing_no_longer_depends_on_a_comma():
    """With and without the comma, and in natural order, the same person scores
    the same. Whole-string JW gave 0.6467 / 0.8359 / 0.9368."""
    scores = {listed: _name("ocawa ban taven", listed)[0].score_contribution
              for listed in ("bin taven ocawa", "BIN TAVEN, Ocawa", "Ocawa BIN TAVEN")}
    assert len({round(s, 4) for s in scores.values()}) == 1
    for s in scores.values():
        assert s == pytest.approx(0.9667, abs=0.0005)
        assert s >= MATCH_THRESHOLD


def test_surname_first_now_clears_the_floor_and_evaluates_fields():
    row, t = _name("ocawa ban taven", "bin taven ocawa")
    assert row.score_contribution >= NAME_EVAL_FLOOR
    et = next(r for r in t.comparisons if r.field == "entity_type")
    assert et.method != "not_evaluated"


def test_reordered_name_is_exact():
    row, _ = _name("jon awyler", "Awyler Jon")
    assert row.result == "exact"


def test_person_vs_own_company_now_scores_full_on_the_name():
    """ACCEPTED CONSEQUENCE of plain OFAC-style (no guard): the composite counts
    only screened tokens, so the listing's company words are ignored. The
    entity-type penalty (-0.30) is what separates them."""
    row, _ = _name("rafiy farvi", "rafiy farvi trading llc")
    assert row.score_contribution == pytest.approx(1.0, abs=0.0005)
    assert row.result == "exact"


def test_method_is_labelled_ofac():
    row, _ = _name("jon awyler", "jon ewyler")
    assert row.method == "ofac_name_similarity"


def test_alias_uses_the_same_rule():
    t = _trace(id="al", search_fields="Name", search_fields_value="jon awyler",
               xml_entity_type="Individual", xml_entity_name="Robert Quillon",
               xml_listing=("Entity Type: Individual  Listed Name: Robert Quillon  "
                            "AKA: Awyler Jon  "))
    alias = next(r for r in t.comparisons if r.field == "alias")
    assert alias.score_contribution == pytest.approx(1.0, abs=0.0005)
    assert alias.method == "ofac_name_similarity"
