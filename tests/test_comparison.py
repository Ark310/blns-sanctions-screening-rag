"""Tests for app/comparison.py -- the deterministic comparison trace used by
/adjudicate/fast. Every assertion here is on pure functions: no LLM, no Ollama,
no Chroma. If any of these need a network, the module is wrong.
"""
import pytest

from models.adjudication import CaseInput, COMPARISON_FIELDS
from app.pipeline import parse_case
from app.comparison import (
    UNKNOWN as UNKNOWN_STR, _WEIGHTS, build_comparison_trace, canonical_tokens,
    token_set_ratio,
)


def _trace(**kw):
    case = CaseInput(**kw)
    return build_comparison_trace(case, parse_case(case))


def _row(trace, field):
    return next(r for r in trace.comparisons if r.field == field)


def _check(trace, name):
    return next(c for c in trace.blocking_checks if c.check == name)


# --- canonicalization -------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Globex Imports, S.A.", {"globex", "imports", "sa"}),
    ("Globex Imports SA", {"globex", "imports", "sa"}),
    ("Koninklijke N.V.", {"koninklijke", "nv"}),
    ("Widgets L.L.C.", {"widgets", "llc"}),
])
def test_dotted_suffixes_canonicalize_to_single_token(text, expected):
    """S.A./N.V./L.L.C. must fold to one token. app/blocking.py splits these into
    single letters, which makes 'Globex Imports SA' vs 'Globex Imports, S.A.'
    look like a company-vs-individual conflict."""
    assert canonical_tokens(text) == expected


@pytest.mark.parametrize("accented,plain", [
    ("Maria Bermúdez", "Maria Bermudez"),
    ("José Müller", "Jose Muller"),
    ("Ångström Holdings", "Angstrom Holdings"),
    ("François Lefèvre", "Francois Lefevre"),
])
def test_diacritics_fold_to_ascii(accented, plain):
    """Non-ASCII letters used to act as token delimiters, so 'Bermúdez' split
    into {fern, ndez} and scored 0.25 against 'Bermudez' instead of 1.0. That
    systematically under-scores every non-English name."""
    assert canonical_tokens(accented) == canonical_tokens(plain)


def test_accented_name_scores_as_an_exact_match():
    t = _trace(id="acc1", search_fields="Name", search_fields_value="Maria Bermudez",
               xml_entity_name="Maria Bermúdez")
    row = _row(t, "name")
    assert row.result == "exact"
    assert row.normalized_candidate == "bermudez maria"


def test_token_set_ratio_is_one_for_same_tokens_different_order():
    assert token_set_ratio("Smith John", "John Smith") == 1.0


def test_token_set_ratio_is_zero_for_disjoint_tokens():
    assert token_set_ratio("Acme Corp", "Zenith Holdings") == 0.0


# --- delimiter handling (pipe or comma), /fast only -------------------------

def test_pipe_delimited_values_align_to_field_names():
    """Production comma format still works; the pipe format used by the caller
    must also align, instead of silently collapsing to raw-only."""
    t = _trace(id="p1", search_fields="Beneficiary Name, Country",
               search_fields_value="Globex Imports SA | Costa Rica",
               xml_entity_name="Globex Imports, S.A.",
               xml_listing="Name: Globex Imports, S.A.   Country: Costa Rica   ")
    assert _row(t, "name").input_value == "Globex Imports SA"
    assert _row(t, "address.country").input_value == "Costa Rica"


def test_comma_delimited_values_still_align():
    t = _trace(id="c1", search_fields="Name,Country",
               search_fields_value="VEXA LIMITED,United Kingdom",
               xml_entity_name="Vexa INC",
               xml_listing="Name: Vexa INC   Country: United Kingdom   ")
    assert _row(t, "name").input_value == "VEXA LIMITED"
    assert _row(t, "address.country").input_value == "United Kingdom"


def test_count_mismatch_is_reported_not_silently_dropped():
    """3 field names vs 2 values cannot be aligned. The trace must say so in the
    'other' row rather than emitting nothing (today's silent behaviour)."""
    t = _trace(id="m1", search_fields="Name, Country, DOB",
               search_fields_value="Acme Ltd | Panama",
               xml_entity_name="Acme Limited")
    assert "could not be aligned" in _row(t, "other").notes


# --- schema stability -------------------------------------------------------

def test_rows_are_emitted_in_canonical_order():
    t = _trace(id="e1", search_fields="Name,Country,DOB",
               search_fields_value="Acme Ltd,Panama,1970-01-01",
               xml_entity_name="Acme Limited",
               xml_listing="Name: Acme Limited   Country: Panama   DOB: 1970-01-01   ")
    fields = [r.field for r in t.comparisons]
    assert fields == [f for f in COMPARISON_FIELDS if f in set(fields)]


def test_rows_unknown_on_both_sides_are_omitted():
    """Nothing on either side means nothing was compared -- the row is noise."""
    t = _trace(id="o1", search_fields="Name", search_fields_value="Acme Ltd",
               xml_entity_name="Acme Limited")
    fields = {r.field for r in t.comparisons}
    assert "name" in fields
    for empty in ("dob", "address", "address.city", "address.state", "id", "other"):
        assert empty not in fields


def test_row_kept_when_only_one_side_has_a_value():
    """A screened value with no listing counterpart is audit-relevant: we had
    data and still could not verify it. That must stay visible."""
    t = _trace(id="o2", search_fields="Name,DOB", search_fields_value="John Smith,1970-01-01",
               xml_entity_name="John Smith")
    dob = _row(t, "dob")
    assert dob.input_value == "1970-01-01"
    assert dob.candidate_value == UNKNOWN_STR
    assert dob.result == "unknown"


def test_alias_row_omitted_when_listing_has_no_akas():
    """Do not fabricate an alias input from the screened name when there is
    nothing on the listing side to compare it against."""
    t = _trace(id="o3", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.",
               xml_listing="Entity Type: Company. Reason: Adverse Media.")
    assert "alias" not in {r.field for r in t.comparisons}


# --- tolerant listing extraction (period / end-of-string terminated) --------

def test_country_parsed_from_period_terminated_listing():
    """'Country: Costa Rica.' -- ingest.parse_listing needs 2+ trailing spaces
    and returns [], so /fast re-extracts it."""
    t = _trace(id="tl1", search_fields="Name, Country",
               search_fields_value="Globex Imports SA | Costa Rica",
               xml_entity_name="Globex Imports, S.A.",
               xml_listing="Entity Type: Company. Reason: Adverse Media. Country: Costa Rica.")
    row = _row(t, "address.country")
    assert row.candidate_value == "Costa Rica"
    assert row.result == "exact"
    assert _check(t, "country_overlap").result == "pass"


def test_country_still_parsed_from_two_space_listing():
    """Regression: the production 2+ space format must keep working."""
    t = _trace(id="tl2", search_fields="Name,Country", search_fields_value="Acme Ltd,Costa Rica",
               xml_entity_name="Acme Limited",
               xml_listing="Name: Acme Limited   Country: Costa Rica   Position: x   ")
    assert _row(t, "address.country").candidate_value == "Costa Rica"


def test_country_conflict_detected_from_period_terminated_listing():
    t = _trace(id="tl3", search_fields="Name, Country",
               search_fields_value="Acme Ltd | Panama",
               xml_entity_name="Acme Limited",
               xml_listing="Entity Type: Company. Country: Costa Rica.")
    assert _row(t, "address.country").result == "mismatch"
    assert _check(t, "country_overlap").result == "fail"


def test_aka_parsed_from_period_terminated_listing():
    t = _trace(id="tl4", search_fields="Name", search_fields_value="Globex SA",
               xml_entity_name="Globex Imports, S.A.",
               xml_listing="Entity Type: Company. AKA: Globex SA.")
    row = _row(t, "alias")
    assert row.candidate_value == "Globex SA"
    assert row.result == "exact"


def test_absent_data_yields_unknown_not_a_fabricated_match():
    """The bug this feature exists to fix: with no country on the listing side,
    the country row must be 'unknown', never 'exact'."""
    t = _trace(id="u1", search_fields="Name, Country",
               search_fields_value="Globex Imports SA | Costa Rica",
               xml_entity_name="Globex Imports, S.A.",
               xml_listing="Entity Type: Company. Reason: Adverse Media.")
    row = _row(t, "address.country")
    assert row.result == "unknown"
    assert row.candidate_value == "unknown"
    assert row.score_contribution == 0.0


_DAVID_HALE_LISTING = (
    "Entity  Name: David Hale  Reference No.:42003030  Reason:   Notes:charged.  "
    "Address Information       Address Type: Unknown  Street 1: Alder Terrace  "
    "Street 2: East Meadow, England  City: KINGSTON UPON HULL  "
    "Country: United Kingdom       AKA Listing NOT AVAILABLE    "
    "Additional Information       DOB: 1958-00-00       Position: Charged.  "
)


def _hale():
    return _trace(id="w1", search_fields="Name,Street Address,Country,City,Province",
                  search_fields_value="David Hale | 88 harbour tower | UNITED KINGDOM | london | London City Of",
                  xml_entity_name="Hale, David", xml_full_name="David Hale",
                  xml_listing=_DAVID_HALE_LISTING)


def test_city_is_extracted_from_the_listing_address_block():
    """'City: KINGSTON UPON HULL' is in the listing but parse_listing never read
    it, so a city MISMATCH was scored 'unknown' and silently excluded."""
    assert _row(_hale(), "address.city").candidate_value == "KINGSTON UPON HULL"


def test_street_is_extracted_from_the_listing_address_block():
    assert "Alder Terrace" in _row(_hale(), "address").candidate_value


def test_city_mismatch_is_detected_for_a_different_person():
    row = _row(_hale(), "address.city")
    assert row.result == "mismatch"


def test_wrong_city_stops_the_score_reading_as_a_perfect_match():
    """The headline symptom: this is a DIFFERENT David Hale (London vs Newcastle)
    and the trace reported deterministic_score 1.00."""
    t = _hale()
    assert t.deterministic_score < 0.85


def test_row_contributions_sum_to_the_deterministic_score():
    """Normalising the total while leaving rows raw made the trace contradict
    itself -- rows showed 0.45 under a headline of 1.00."""
    t = _hale()
    assert sum(r.score_contribution for r in t.comparisons) == pytest.approx(
        t.deterministic_score, abs=0.001
    )


def test_structurally_unavailable_fields_are_omitted():
    """No street/city/state is extracted from a listing, so with nothing on either
    side these rows carry no information and are dropped."""
    t = _trace(id="s1", search_fields_value="Acme", xml_entity_name="Acme")
    fields = {r.field for r in t.comparisons}
    assert not ({"address", "address.city", "address.state"} & fields)


# --- comparison results -----------------------------------------------------

def test_name_exact_after_suffix_canonicalization():
    t = _trace(id="n1", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.")
    row = _row(t, "name")
    assert row.result == "exact"
    assert row.normalized_input == row.normalized_candidate
    assert row.method == "token_set_ratio"


def test_name_partial_on_shared_but_unequal_tokens():
    t = _trace(id="n2", search_fields="Name", search_fields_value="John Michael Smith",
               xml_entity_name="John Smith")
    assert _row(t, "name").result == "partial"


def test_name_mismatch_on_disjoint_tokens():
    t = _trace(id="n3", search_fields="Name", search_fields_value="Jane Q Public",
               xml_entity_name="John Smith")
    assert _row(t, "name").result == "mismatch"


def test_alias_compares_against_listing_akas():
    t = _trace(id="a1", search_fields="Name", search_fields_value="Xchange",
               xml_entity_name="Quantix Inc",
               xml_listing="Name: Quantix Inc   Full: Xchange   ")
    assert _row(t, "alias").result in ("exact", "partial")
    assert "Xchange" in _row(t, "alias").candidate_value


def test_dob_conflict_detected_when_both_sides_present():
    t = _trace(id="d1", search_fields="Name,DOB", search_fields_value="John Smith,1970-01-01",
               xml_entity_name="John Smith",
               xml_listing="Name: John Smith   DOB: 1985-05-05   ")
    assert _row(t, "dob").result == "mismatch"
    assert _check(t, "dob_conflict").result == "fail"


def test_dob_check_unknown_when_listing_has_no_dob():
    t = _trace(id="d2", search_fields="Name,DOB", search_fields_value="John Smith,1970-01-01",
               xml_entity_name="John Smith")
    assert _check(t, "dob_conflict").result == "unknown"


# --- blocking checks --------------------------------------------------------

def test_all_four_blocking_checks_present():
    t = _trace(id="b1", search_fields_value="Acme", xml_entity_name="Acme")
    assert [c.check for c in t.blocking_checks] == [
        "country_overlap", "entity_type_conflict", "dob_conflict", "name_overlap",
    ]


def test_entity_type_conflict_not_triggered_by_dotted_suffix():
    """Regression for the app/blocking.py S.A. bug: these are both companies."""
    t = _trace(id="b2", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.")
    assert _check(t, "entity_type_conflict").result == "pass"


@pytest.mark.parametrize("name", [
    "THE BANK OF PORT AURORA",
    "The Bank of Port Aurora Trust Company",
    "Northgate Trust",
    "Goldfield Capital Partners",
    "Sunward Life Financial",
    "Maplecrest Securities",
])
def test_financial_institutions_are_recognised_as_companies(name):
    """Regression: _COMPANY_MARKERS lacked 'bank'/'trust'/'capital', so
    'THE BANK OF PORT AURORA' was classified an individual and every subsidiary
    match raised a false entity_type_conflict."""
    from app.comparison import _looks_company
    assert _looks_company(name)


def test_no_entity_conflict_between_a_bank_and_its_subsidiary():
    t = _trace(id="bank1", search_fields="Name",
               search_fields_value="THE BANK OF PORT AURORA",
               xml_entity_name="The Bank of Port Aurora Trust Company")
    assert _check(t, "entity_type_conflict").result == "pass"


def test_person_still_conflicts_with_a_bank():
    t = _trace(id="bank2", search_fields="Name", search_fields_value="Maria Bermudez",
               xml_entity_name="The Bank of Port Aurora")
    assert _check(t, "entity_type_conflict").result == "fail"


def test_entity_type_conflict_detected_for_company_vs_person():
    t = _trace(id="b3", search_fields="Name", search_fields_value="Acme Holdings Ltd",
               xml_entity_name="Maria Bermudez")
    assert _check(t, "entity_type_conflict").result == "fail"


def test_country_overlap_passes_on_match():
    t = _trace(id="b4", search_fields="Name,Country", search_fields_value="Acme Ltd,Costa Rica",
               xml_entity_name="Acme Limited",
               xml_listing="Name: Acme Limited   Country: Costa Rica   ")
    assert _check(t, "country_overlap").result == "pass"


def test_country_overlap_fails_on_conflict():
    t = _trace(id="b5", search_fields="Name,Country", search_fields_value="Acme Ltd,Panama",
               xml_entity_name="Acme Limited",
               xml_listing="Name: Acme Limited   Country: Costa Rica   ")
    assert _check(t, "country_overlap").result == "fail"


# --- score ------------------------------------------------------------------

def test_exact_match_on_the_only_comparable_field_scores_one():
    """The headline fix: with only 'name' comparable, an exact name match earned
    0.45/1.00 because absent fields were scored as disagreement. A perfect match
    on the available evidence must read 1.0."""
    t = _trace(id="sc1", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.")
    assert t.deterministic_score == pytest.approx(1.0)


def test_evidence_coverage_reports_how_much_could_be_checked():
    """Score 1.0 with coverage 0.45 means 'everything checkable matched, but we
    could only check 45% of the evidence base' -- the pair a reviewer needs."""
    t = _trace(id="sc2", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.")
    assert t.evidence_coverage == pytest.approx(_WEIGHTS["name"])   # name was the only checkable field


def test_partial_match_scores_proportionally():
    t = _trace(id="sc3", search_fields="Name", search_fields_value="John Michael Smith",
               xml_entity_name="John Smith")
    assert t.deterministic_score == pytest.approx(2 / 3, abs=0.01)


def test_score_and_coverage_are_zero_when_nothing_is_comparable():
    t = _trace(id="sc4")
    assert t.deterministic_score == 0.0
    assert t.evidence_coverage == 0.0


def test_coverage_rises_as_more_fields_become_comparable():
    thin = _trace(id="sc5a", search_fields="Name", search_fields_value="John Smith",
                  xml_entity_name="John Smith")
    rich = _trace(id="sc5b", search_fields="Name,Country,DOB,Reference,City",
                  search_fields_value="John Smith,United Kingdom,1970-01-01,4200202,London",
                  xml_entity_name="John Smith",
                  xml_listing=("Name: John Smith   Country: United Kingdom   DOB: 1970-01-01   "
                               "Full: Johnny Smith   Reference No: 4200202   City: London   "))
    assert rich.evidence_coverage > thin.evidence_coverage
    assert 0.0 <= rich.deterministic_score <= 1.0


def test_score_never_exceeds_one():
    t = _trace(id="sc6", search_fields="Name,Country",
               search_fields_value="Acme Limited,Costa Rica",
               xml_entity_name="Acme Limited",
               xml_listing="Name: Acme Limited   Country: Costa Rica   ")
    assert 0.0 <= t.deterministic_score <= 1.0


# --- purity -----------------------------------------------------------------

def test_trace_is_deterministic_across_repeated_calls():
    kw = dict(id="r1", search_fields="Name,Country", search_fields_value="Acme Ltd | Panama",
              xml_entity_name="Acme Limited", xml_listing="Name: Acme Limited   Country: Panama   ")
    assert _trace(**kw).model_dump() == _trace(**kw).model_dump()
