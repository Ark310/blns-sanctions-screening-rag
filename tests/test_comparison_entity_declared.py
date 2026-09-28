"""Entity type is compared ONLY when both sides declare it.

A side that declares nothing (no xml_entity_type on our side, no "Entity Type:" in
the listing) is "not provided": the entity row is UNKNOWN, scores 0.00, and the
entity_type_conflict check reads unknown. The type is never guessed from name
words. Observed defect: "Silverbrookhamilton" (our Type blank, no company word)
was guessed as an individual and charged -0.30 against a declared corporate listing.

Pure functions only: no LLM, no Ollama, no Chroma.
"""
import pytest

from app.comparison import build_comparison_trace
from app.pipeline import parse_case
from models.adjudication import CaseInput


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(trace, field):
    return next((r for r in trace.comparisons if r.field == field), None)


def _check(trace, name):
    return next(c for c in trace.blocking_checks if c.check == name)


def _pwc(our_type=None, listing_type="corporate"):
    listing = "Listed Name: Silverbrookhamilton LLP  "
    if listing_type:
        listing += f"Entity Type: {listing_type}  "
    return _trace(id="sbh", search_fields="Name", search_fields_value="Silverbrookhamilton",
                  xml_entity_type=our_type, xml_entity_name="Silverbrookhamilton LLP",
                  xml_listing=listing)


def test_our_type_blank_is_not_guessed_and_not_penalised():
    t = _pwc(our_type=None)
    row = _row(t, "entity_type")
    assert row.input_value == "unknown"
    assert row.result == "unknown"
    assert row.score_contribution == 0.0
    assert _check(t, "entity_type_conflict").result == "unknown"
    assert "screened: not provided" in row.notes
    assert "listing: declared company" in row.notes


def test_listing_type_blank_is_not_guessed_either():
    t = _trace(id="kh", search_fields="Name", search_fields_value="Kong Hong",
               xml_entity_type="Corporate", xml_entity_name="Kong Hong",
               xml_listing="Listed Name: Kong Hong  ")
    row = _row(t, "entity_type")
    assert row.candidate_value == "unknown"
    assert row.result == "unknown"
    assert row.score_contribution == 0.0
    assert "listing: not provided" in row.notes


def test_neither_side_declared_emits_no_entity_row():
    t = _trace(id="none", search_fields="Name", search_fields_value="Maya Sharma",
               xml_entity_name="Maya Sharma", xml_listing="Listed Name: Maya Sharma  ")
    assert _row(t, "entity_type") is None
    assert _check(t, "entity_type_conflict").result == "unknown"


@pytest.mark.parametrize("ours, listed, result, points, check", [
    ("Corporate", "corporate", "exact", 0.00, "pass"),
    ("Individual", "individual", "exact", 0.00, "pass"),
    ("Corporate", "individual", "mismatch", -0.30, "fail"),
    ("Individual", "corporate", "mismatch", -0.30, "fail"),
])
def test_both_declared_still_compared(ours, listed, result, points, check):
    t = _pwc(our_type=ours, listing_type=listed)
    row = _row(t, "entity_type")
    assert row.result == result
    assert row.score_contribution == pytest.approx(points)
    assert _check(t, "entity_type_conflict").result == check


def test_pwc_score_no_longer_loses_thirty():
    """The reported rows: identical name, our Type blank, listing corporate."""
    assert _pwc(our_type=None).deterministic_score == pytest.approx(1.00, abs=0.0005)


def test_dob_still_needs_two_declared_individuals():
    t = _trace(id="dob", search_fields="Name, DOB", search_fields_value="jon awyler | 1970-01-01",
               xml_entity_name="Jon Awyler",
               xml_listing="Entity Type: Individual  Listed Name: Jon Awyler  DOB: 1970-01-01  ")
    assert _row(t, "dob").result == "exact"
    assert _row(t, "dob").score_contribution == 0.0      # our side not declared
