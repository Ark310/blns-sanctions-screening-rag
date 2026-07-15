# tests/test_evaluate.py
from evaluate import expected_disposition, agreement_report


def test_expected_disposition_mapping():
    assert expected_disposition("likely_not_match") == "CLEAR"
    assert expected_disposition("likely_match") == "FLAG"
    assert expected_disposition("pep") == "REVIEW"
    assert expected_disposition("unclear") == "REVIEW"
    assert expected_disposition("something_else") == "REVIEW"  # safe default


def test_agreement_report_counts():
    pairs = [("CLEAR", "CLEAR"), ("CLEAR", "REVIEW"), ("FLAG", "FLAG"), ("REVIEW", "REVIEW")]
    rep = agreement_report(pairs)
    assert rep["n"] == 4
    assert rep["agree"] == 3
    assert abs(rep["agreement_rate"] - 0.75) < 1e-9
    assert rep["confusion"]["CLEAR->REVIEW"] == 1
    assert rep["confusion"]["CLEAR->CLEAR"] == 1


def test_agreement_report_empty():
    rep = agreement_report([])
    assert rep["n"] == 0 and rep["agreement_rate"] == 0.0
