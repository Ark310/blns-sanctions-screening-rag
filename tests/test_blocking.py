# tests/test_blocking.py
from models.adjudication import ParsedCase
from app.blocking import run_blocking_checks, format_blocking, BlockingResult


def _parsed(search_raw, matched, countries):
    return ParsedCase(search={"raw": search_raw}, matched_names=matched,
                      listing={"raw": "", "countries": countries, "listed_name": (matched[0] if matched else None),
                               "akas": [], "position": None, "notes": None},
                      query_text="q")


def test_entity_type_mismatch_company_vs_person_fails():
    p = _parsed("ACME TRADING LTD", ["John Michael Smith"], [])
    res = run_blocking_checks(p)
    et = next(c for c in res.checks if c.name == "entity_type")
    assert et.result == "fail"


def test_entity_type_company_vs_company_passes():
    p = _parsed("Global Horizon Trading Ltd", ["Global Horizon Trading Limited"], [])
    et = next(c for c in run_blocking_checks(p).checks if c.name == "entity_type")
    assert et.result == "pass"


def test_country_conflict_fails_when_disjoint():
    p = _parsed("ACME | COLOMBIA", ["ACME"], ["Mexico"])
    p.search = {"raw": "ACME", "Beneficiary Country": "Colombia"}
    cc = next(c for c in run_blocking_checks(p).checks if c.name == "country_consistency")
    assert cc.result == "fail"


def test_country_unknown_when_missing():
    p = _parsed("ACME", ["ACME"], [])
    cc = next(c for c in run_blocking_checks(p).checks if c.name == "country_consistency")
    assert cc.result == "unknown"


def test_name_overlap_pass_and_fail():
    p_pass = _parsed("John Michael Smith", ["Smith, John Michael"], [])
    assert next(c for c in run_blocking_checks(p_pass).checks if c.name == "name_overlap").result == "pass"
    p_fail = _parsed("Alpha Beta", ["Gamma Delta"], [])
    assert next(c for c in run_blocking_checks(p_fail).checks if c.name == "name_overlap").result == "fail"


def test_format_blocking_renders_all_checks():
    p = _parsed("ACME LTD", ["ACME LIMITED"], ["Brazil"])
    text = format_blocking(run_blocking_checks(p))
    for name in ["entity_type", "country_consistency", "name_overlap", "id_presence"]:
        assert name in text
