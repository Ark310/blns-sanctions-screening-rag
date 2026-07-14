import json

from ingest.verdict import heuristic_verdict, extract_verdict
from models.schemas import VerdictLabel
from tests.conftest import FakeTransport
from app.llm import LLMClient


def test_heuristic_negative():
    v = heuristic_verdict("WITHOUT PREJUDICE IT IS LIKELY NOT A MATCH, DIFFERENT LOCATION")
    assert v.label == "likely_not_match"
    assert "different location" in v.tags


def test_heuristic_not_a_positive_match_is_negative():
    v = heuristic_verdict("DOES NOT APPEAR TO BE A POSITIVE MATCH AS THE BENE IS A BUSINESS")
    assert v.label == "likely_not_match"


def test_heuristic_positive_with_threshold_tag():
    v = heuristic_verdict("LIKELY THIS IS A POSITIVE MATCH. ONLY 1 DEAL, WELL BELOW THE THRESHOLD")
    assert v.label == "likely_match"
    assert "below threshold" in v.tags


def test_heuristic_unclear():
    assert heuristic_verdict("see attached").label == "unclear"


def test_extract_verdict_falls_back_without_llm():
    v = extract_verdict("LIKELY NOT A MATCH")
    assert v.label == "likely_not_match"


def test_extract_verdict_uses_llm():
    resp = {"message": {"content": json.dumps({"label": "pep", "tags": ["soe"]})}}
    llm = LLMClient("http://x", "m", transport=FakeTransport(resp))
    v = extract_verdict("SOE LINKED TO TELECOM SECTOR", llm=llm)
    assert v.label == "pep"


def test_extract_verdict_llm_error_falls_back():
    # transport returns malformed content on every attempt -> LLMError -> heuristic
    bad = {"message": {"content": "garbage"}}
    llm = LLMClient("http://x", "m", max_retries=1, transport=FakeTransport([bad, bad]))
    v = extract_verdict("LIKELY NOT A MATCH, DIFFERENT NAME", llm=llm)
    assert v.label == "likely_not_match"
    assert "different name" in v.tags
