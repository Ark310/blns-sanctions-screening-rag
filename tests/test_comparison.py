"""Tests for app/comparison.py -- the deterministic comparison trace used by
/adjudicate/fast. Every assertion here is on pure functions: no LLM, no Ollama,
no Chroma. If any of these need a network, the module is wrong.
"""
import pytest

from models.adjudication import CaseInput, COMPARISON_FIELDS
from app.pipeline import parse_case
from app.comparison import (
    UNKNOWN as UNKNOWN_STR, _MAX_IMPACT, build_comparison_trace, canonical_tokens,
    jaro_winkler, ofac_name_similarity, token_set_ratio,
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


def test_name_matches_the_best_variant_not_the_joined_blob():
    """A vendor supplies several name variants; matching ANY of them is a match.
    Joining them and comparing as one string diluted an exact hit to 'partial' --
    'Skyvale AirlInes' scored 0.40 against a candidate list containing it."""
    t = _trace(id="bv1", search_fields="Name", search_fields_value="Skyvale AirlInes",
               xml_entity_name="Deutsche Skyvale Aktiengesellschaft",
               xml_best_name="Skyvale AG", xml_full_name="Skyvale AirlInes")
    assert _row(t, "name").result == "exact"


def test_best_variant_does_not_invent_a_match():
    t = _trace(id="bv2", search_fields="Name", search_fields_value="Totally Different Ltd",
               xml_entity_name="Deutsche Skyvale Aktiengesellschaft",
               xml_best_name="Skyvale AG")
    assert _row(t, "name").result == "mismatch"


def test_sharp_s_folds_to_ss():
    """NFKD does not decompose 'ß', so it acted as a token delimiter and
    'Straße' became {stra, e} instead of {strasse}."""
    assert canonical_tokens("Lindner Straße 151-153") == canonical_tokens("Lindner Strasse 151 - 153")


@pytest.mark.parametrize("name", [
    "Skyvale Airlines",
    "Deutsche Skyvale Aktiengesellschaft",
    "Dunes Airways",
    "Seabright Line",
    "Voltaris Energy AG",
])
def test_corporate_forms_are_recognised_as_companies(name):
    """'Skyvale Airlines' read as an individual, raising a false
    entity_type_conflict that the model then cited as grounds to clear."""
    from app.comparison import _looks_company
    assert _looks_company(name)


def test_declared_entity_type_overrides_the_keyword_guess():
    """Only declared types are compared -- never a guess from name tokens. With the
    listing silent the check cannot run; once it declares, the declared pair is used."""
    t = _trace(id="et1", xml_entity_type="Corporate", search_fields="Name",
               search_fields_value="Zeta Qux",           # no corporate keywords at all
               xml_entity_name="Zeta Qux Holdings")
    assert _check(t, "entity_type_conflict").result == "unknown"
    t = _trace(id="et1b", xml_entity_type="Corporate", search_fields="Name",
               search_fields_value="Zeta Qux", xml_entity_name="Zeta Qux Holdings",
               xml_listing="Entity Type: Company   Listed Name: Zeta Qux Holdings   ")
    assert _check(t, "entity_type_conflict").result == "pass"


def test_declared_individual_still_conflicts_with_a_company():
    """Names must clear NAME_EVAL_FLOOR before any field is compared, so this
    pairs identical names and lets the two DECLARED types disagree."""
    t = _trace(id="et2", xml_entity_type="Individual", search_fields="Name",
               search_fields_value="Acme Holdings Ltd",
               xml_entity_name="Acme Holdings Ltd",
               xml_listing="Entity Type: Company   Listed Name: Acme Holdings Ltd   ")
    assert _check(t, "entity_type_conflict").result == "fail"


def test_entity_type_is_not_checked_below_the_name_floor():
    """A person's name against a company's scores 0.4429 -- far below 0.65 -- so
    no field is compared and the check reports unknown rather than fail."""
    t = _trace(id="et2b", xml_entity_type="Individual", search_fields="Name",
               search_fields_value="Maria Bermudez",
               xml_entity_name="Acme Holdings Ltd")
    assert _check(t, "entity_type_conflict").result == "unknown"
    assert _row(t, "entity_type").method == "not_evaluated"


def test_city_matches_when_present_among_several_listing_addresses():
    """A listing with several addresses joins its cities; membership must be
    tested the way country already is, not string equality on the whole join."""
    t = _trace(id="mc1", search_fields="Name,City",
               search_fields_value="Acme Ltd,Cologne",
               xml_entity_name="Acme Ltd",
               xml_listing=("Name: Acme Ltd   Address Information   City: Cologne   "
                            "Country: Germany   Address Type: Unknown   "
                            "City: Frankfurt am Main   Country: Germany   "))
    assert _row(t, "address.city").result == "exact"


def test_city_still_mismatches_when_genuinely_absent():
    t = _trace(id="mc2", search_fields="Name,City",
               search_fields_value="Acme Ltd,Madrid",
               xml_entity_name="Acme Ltd",
               xml_listing="Name: Acme Ltd   City: Cologne   Country: Germany   ")
    assert _row(t, "address.city").result == "mismatch"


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


def test_wrong_city_is_detected_but_barely_moves_the_points_score():
    """A DIFFERENT David Hale: London vs Kingston upon Hull.

    The city conflict is still DETECTED -- that was the original fix and it holds.
    But under the approved points table a city mismatch is worth -0.01 against an
    exact name worth +1.00, so the headline reads 1.04 and clears MATCH_THRESHOLD.
    The weighted scheme this replaced scored the same case 0.7143.

    This test exists to make that trade-off visible rather than silent: the
    evidence is in the trace, the arithmetic simply no longer acts on it.
    """
    t = _hale()
    assert _row(t, "address.city").result == "mismatch"
    assert _row(t, "address.city").score_contribution == pytest.approx(-0.01)
    assert t.deterministic_score == pytest.approx(1.04, abs=0.005)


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
    assert row.method == "ofac_name_similarity"


def test_name_with_an_extra_middle_name_stays_partial():
    """OFAC-style keeps the higher of whole-string (0.8241) and per-part (2 of 3
    screened tokens matched, 0.6667), so a dropped middle name stays above the
    0.80 gate."""
    t = _trace(id="n2", search_fields="Name", search_fields_value="John Michael Smith",
               xml_entity_name="John Smith")
    assert _row(t, "name").result == "partial"
    assert _row(t, "name").score_contribution == pytest.approx(0.8241, abs=0.0005)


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
    """Regression for the app/blocking.py S.A. bug: never a false conflict. Neither
    side declares a type, so the check does not run at all."""
    t = _trace(id="b2", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.")
    assert _check(t, "entity_type_conflict").result == "unknown"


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
    assert _check(t, "entity_type_conflict").result == "unknown"   # nothing declared


def test_person_still_conflicts_with_a_bank():
    """Names are matched so the floor is cleared. A declared individual against a
    listing declared as a company is a conflict; with the listing silent it is not
    (the name alone is not a declaration)."""
    t = _trace(id="bank2", xml_entity_type="Individual", search_fields="Name",
               search_fields_value="The Bank of Port Aurora",
               xml_entity_name="The Bank of Port Aurora",
               xml_listing="Entity Type: Company   Listed Name: The Bank of Port Aurora   ")
    assert _check(t, "entity_type_conflict").result == "fail"
    t = _trace(id="bank2b", xml_entity_type="Individual", search_fields="Name",
               search_fields_value="The Bank of Port Aurora",
               xml_entity_name="The Bank of Port Aurora")
    assert _check(t, "entity_type_conflict").result == "unknown"


def test_entity_type_conflict_detected_for_company_vs_person():
    """Company declared on the screened side, individual declared by the listing.
    Without the screened declaration the word 'Ltd' is not enough: unknown."""
    t = _trace(id="b3", xml_entity_type="Corporate", search_fields="Name",
               search_fields_value="Acme Holdings Ltd", xml_entity_name="Acme Holdings Ltd",
               xml_listing="Entity Type: Individual   Listed Name: Acme Holdings Ltd   ")
    assert _check(t, "entity_type_conflict").result == "fail"
    t = _trace(id="b3b", search_fields="Name", search_fields_value="Acme Holdings Ltd",
               xml_entity_name="Acme Holdings Ltd",
               xml_listing="Entity Type: Individual   Listed Name: Acme Holdings Ltd   ")
    assert _check(t, "entity_type_conflict").result == "unknown"
    assert _row(t, "entity_type").score_contribution == 0.0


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
    """Coverage is the share of the maximum possible impact that was checkable --
    the second half of the pair a reviewer needs. Here only the name could be
    compared: neither side declares a type, and there is no country, city, state,
    DOB or id."""
    t = _trace(id="sc2", search_fields="Name", search_fields_value="Globex Imports SA",
               xml_entity_name="Globex Imports, S.A.")
    checkable = _MAX_IMPACT["name"]
    assert t.evidence_coverage == pytest.approx(checkable / sum(_MAX_IMPACT.values()),
                                                abs=0.005)


def test_partial_match_scores_proportionally():
    """Jaro-Winkler reads the shared characters of the dropped middle name, where
    Jaccard scored the same pair 2/3 on whole-token overlap."""
    t = _trace(id="sc3", search_fields="Name", search_fields_value="John Michael Smith",
               xml_entity_name="John Smith")
    assert t.deterministic_score == pytest.approx(
        ofac_name_similarity("John Michael Smith", "John Smith"), abs=0.005)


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
    assert -0.53 <= rich.deterministic_score <= 1.38


def test_score_stays_inside_the_points_range():
    """Max is name 1.00 + every field matching (+0.38); min is a zero-similarity
    name plus every penalty (-0.53)."""
    t = _trace(id="sc6", search_fields="Name,Country",
               search_fields_value="Acme Limited,Costa Rica",
               xml_entity_name="Acme Limited",
               xml_listing="Name: Acme Limited   Country: Costa Rica   ")
    assert -0.53 <= t.deterministic_score <= 1.38


# --- purity -----------------------------------------------------------------

def test_trace_is_deterministic_across_repeated_calls():
    kw = dict(id="r1", search_fields="Name,Country", search_fields_value="Acme Ltd | Panama",
              xml_entity_name="Acme Limited", xml_listing="Name: Acme Limited   Country: Panama   ")
    assert _trace(**kw).model_dump() == _trace(**kw).model_dump()


@pytest.mark.parametrize("declared,expect_company", [
    ("Individual", False), ("individual", False), ("PERSON", False),
    ("Corporate", True), ("corporate", True), ("Company", True),
    ("Entity", True), ("Vessel", True), ("Aircraft", True),
])
def test_xml_entity_type_values_the_caller_may_send(declared, expect_company):
    from app.comparison import declared_entity_type
    assert declared_entity_type(declared) is expect_company


def test_unset_or_unrecognised_entity_type_falls_back_to_inference():
    from app.comparison import declared_entity_type
    assert declared_entity_type(None) is None
    assert declared_entity_type("") is None
    assert declared_entity_type("Zzz") is None


def test_declared_corporate_prevents_the_skyvale_false_conflict():
    """The reported failure: 'Skyvale AirlInes' carries no corporate keyword the
    old marker list knew, so it read as an individual and the check failed. The
    listing declares no type, so the check now cannot run -- and never fails."""
    t = _trace(id="lh", xml_entity_type="Corporate",
               search_fields="Name,Country,City",
               search_fields_value="Skyvale AirlInes | GERMANY | Cologne",
               xml_entity_name="Deutsche Skyvale Aktiengesellschaft",
               xml_best_name="Skyvale AG", xml_full_name="Skyvale AirlInes",
               xml_listing="Entity  Name: Deutsche Skyvale Aktiengesellschaft   City: Cologne   Country: Germany   ")
    assert _check(t, "entity_type_conflict").result == "unknown"
    assert "screened: declared company" in _row(t, "entity_type").notes
    assert "listing: not provided" in _row(t, "entity_type").notes
    assert _row(t, "name").result == "exact"


# --- city/state ambiguity: assert a conflict only when confidently different ---

def _city(screened, listed):
    from app.comparison import _compare
    return _compare("address.city", screened, listed)[0]


def _state(screened, listed):
    from app.comparison import _compare
    return _compare("address.state", screened, listed)[0]


def test_jaro_winkler_basic_properties():
    from app.comparison import jaro_winkler
    assert jaro_winkler("Cologne", "Cologne") == 1.0
    assert jaro_winkler("Madrid", "Cologne") < 0.3
    assert 0.85 < jaro_winkler("Munchen", "Munich") < 1.0


@pytest.mark.parametrize("a,b", [
    ("london", "KINGSTON UPON HULL"),   # the David Hale signal — must survive
    ("Cologne", "Frankfurt am Main"),
    ("Madrid", "Cologne"),
])
def test_confidently_different_cities_stay_a_hard_mismatch(a, b):
    assert _city(a, b) == "mismatch"


@pytest.mark.parametrize("a,b", [
    ("Koln", "Cologne"),                 # same city, different language
    ("Munchen", "Munich"),
])
def test_ambiguous_city_pairs_are_unknown_not_mismatch(a, b):
    """Jaro-Winkler cannot separate 'Munchen/Munich' (0.872, same place) from
    'Toronto/Tortona' (0.872, different places). Asserting either a match or a
    conflict would be a guess, so the honest result is 'not verifiable'."""
    assert _city(a, b) == "unknown"


def test_ambiguous_state_pair_is_unknown_not_mismatch():
    assert _state("Nordrhein-westfalen", "Hesse, North Rhine-Westphalia") == "unknown"


def test_exact_city_membership_still_wins():
    assert _city("Cologne", "Cologne, Frankfurt am Main") == "exact"


def test_country_stays_binary_so_iran_iraq_remains_decisive():
    """Country must NOT get the ambiguity treatment: Iran vs Iraq scores high on
    character similarity but is a decisive conflict in sanctions screening.
    Countries are a small closed vocabulary — they need an alias table, not fuzz."""
    from app.comparison import _compare
    assert _compare("address.country", "Iran", "Iraq")[0] == "mismatch"
    assert _compare("address.country", "Germany", "Germany, Sudan")[0] == "exact"
