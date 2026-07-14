import pytest
from pydantic import ValidationError

from models.schemas import VerdictLabel, CaseRecord, RetrievedCase, UpsertSummary


def test_verdict_label_valid():
    v = VerdictLabel(label="likely_match", tags=["pep"])
    assert v.label == "likely_match"
    assert v.tags == ["pep"]


def test_verdict_label_default_tags():
    assert VerdictLabel(label="unclear").tags == []


def test_verdict_label_rejects_bad_label():
    with pytest.raises(ValidationError):
        VerdictLabel(label="definitely")


def test_case_record_and_retrieved():
    r = CaseRecord(id="1", document="doc", metadata={"k": "v"})
    assert r.id == "1"
    rc = RetrievedCase(id="1", document="doc", metadata={}, distance=0.2)
    assert rc.distance == 0.2


def test_upsert_summary_defaults():
    assert UpsertSummary(upserted=3).skipped == 0
