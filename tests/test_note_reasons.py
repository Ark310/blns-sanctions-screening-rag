"""Analyst notes are read once by the AI into reasons (app/note_reasons.py); Python
checks those reasons on each new alert (app/reason_checks.py). Fakes only."""
import pytest

from app.comparison import build_comparison_trace
from app.note_reasons import annotate, from_note, read_note
from app.pipeline import parse_case
from app.reason_checks import check_reason
from models.adjudication import CaseInput
from models.schemas import CaseRecord
from rag.history import HistoryStore


class FakeLLM:
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    def chat_json(self, system, user, schema, think=None, num_ctx=None):
        out = self.outputs[self.calls]
        self.calls += 1
        if isinstance(out, Exception):
            raise out
        return schema.model_validate(out)


def _trace(value="Asia Trading | Burnaby | British Columbia | Burma", fields="Name, City, State, Country"):
    c = CaseInput(id="N", search_fields=fields, search_fields_value=value,
                  xml_entity_name="Asia Sun Trading",
                  xml_listing="Listed Name: Asia Sun Trading  City: Bahan  State: Yangon Region  Country: Burma  ")
    return build_comparison_trace(c, parse_case(c))


@pytest.fixture
def history(tmp_path):
    h = HistoryStore(str(tmp_path / "h.db"))
    for cid, remarks in (("A", "company names are different"), ("B", "see https://x.example")):
        h.upsert([CaseRecord(id=cid, document="Screened party: Asia Trading.",
                             metadata={"verdict": "likely_not_match", "remarks": remarks})], names={cid: "Asia Trading"})
    return h


def test_read_note_keeps_known_types_and_maps_unknown_ones_to_other():
    llm = FakeLLM({"reasons": [{"reason": "Different Name", "detail": "company names differ"},
                               {"reason": "wrong gender", "detail": "male vs female"}]})
    assert read_note(llm, "company names differ; male vs female") == [
        dict(reason="different name", detail="company names differ", level=""),
                                   dict(reason="other", detail="male vs female", level="")]


def test_an_empty_note_needs_no_ai_call():
    llm = FakeLLM()
    assert read_note(llm, "  ") == [] and llm.calls == 0


def test_annotate_reads_each_note_once(history):
    llm = FakeLLM({"reasons": [{"reason": "different name", "detail": "d"}]}, {"reasons": []})
    assert annotate(history, llm, log=lambda *_: None) == (2, 0)
    assert history.note_reasons("A") == [dict(reason="different name", detail="d", level="")]
    assert history.note_reasons("B") == []
    assert annotate(history, FakeLLM(), log=lambda *_: None) == (0, 0)           # nothing left to read


def test_a_changed_note_is_read_again(history):
    history.set_note_reasons("A", "old note", [])
    assert history.note_reasons("A", "company names are different") is None
    assert ("A", "company names are different") in history.cases_without_note_reasons()


def test_a_failed_read_is_counted_and_left_for_next_time(history):
    llm = FakeLLM(RuntimeError("x"), {"reasons": []})
    assert annotate(history, llm, log=lambda *_: None) == (1, 1)
    assert len(history.cases_without_note_reasons()) == 1


def test_ai_reasons_are_checked_by_python():
    reasons = [dict(reason="different name", detail="Asia Trading vs Asia Sun Trading"),
               dict(reason="different location", detail="client in BC, match in Burma")]
    c = check_reason("anything", _trace(), "", reasons=reasons)
    assert [x["result"] for x in c["checks"]] == ["fails", "holds"]
    assert c["result"] == "fails"
    assert "different location (client in BC, match in Burma): HOLDS" in c["summary"]


def test_a_reason_python_has_no_field_for_is_not_checkable():
    c = check_reason("", _trace(), "", reasons=[dict(reason="different business", detail="NOB differs")])
    assert c["result"] == "not_checkable" and "no field" in c["summary"]


def test_an_empty_ai_reading_is_not_checkable_and_ignores_the_phrase_list():
    c = check_reason("different name", _trace(), "", reasons=[])
    assert c["result"] == "not_checkable" and c["checks"] == []


def test_a_note_never_read_falls_back_to_the_phrase_list():
    assert check_reason("NAME IS DIFFERENT", _trace(), "")["checks"][0]["reason"] == "different name"


def test_the_location_level_is_kept_for_location_reasons_only():
    llm = FakeLLM({"reasons": [{"reason": "different location", "detail": "Canada vs Singapore", "level": "Country"},
                               {"reason": "different name", "detail": "n", "level": "city"},
                               {"reason": "different location", "detail": "BC", "level": "province"}]})
    assert [(r["reason"], r["level"]) for r in read_note(llm, "Canada vs Singapore, n, BC")] == [
        ("different location", "country"), ("different name", ""), ("different location", "state")]


def test_a_country_reason_fails_when_the_countries_now_match():
    c = check_reason("", _trace(), "", reasons=[dict(reason="different location", detail="Canada vs Singapore",
                                                     level="country")])
    assert c["result"] == "fails" and "country: ours Burma / listed Burma (exact)" in c["summary"]
    assert "city" not in c["summary"]


def test_a_city_reason_still_holds_when_only_the_city_differs():
    c = check_reason("", _trace(), "", reasons=[dict(reason="different location", detail="Burnaby vs Bahan",
                                                     level="city")])
    assert c["result"] == "holds"


def test_a_level_with_no_value_on_this_alert_is_not_checkable():
    c = check_reason("", _trace("Asia Trading | Burnaby | British Columbia", "Name, City, State"), "",
                     reasons=[dict(reason="different location", detail="x", level="country")])
    assert c["result"] == "not_checkable" and "no country to compare" in c["summary"]


def test_a_detail_the_note_does_not_contain_is_dropped_but_the_reason_kept():
    llm = FakeLLM({"reasons": [{"reason": "different location", "detail": "client in BC, match in Burma",
                                "level": "country"}]})
    assert read_note(llm, "Our client's name and location were diff from the entity") == [
        dict(reason="different location", detail="", level="country")]


def test_words_run_together_in_the_note_still_count_as_its_own():
    assert from_note("company names different", "not a matchcompany names differentclient in BC")
    assert not from_note("company names are different", "name different")


def test_a_location_reason_with_no_level_is_a_country_reason():
    llm = FakeLLM({"reasons": [{"reason": "different location", "detail": "location were diff", "level": ""},
                               {"reason": "different location", "detail": "x", "level": "planet"}]})
    assert [r["level"] for r in read_note(llm, "location were diff, x")] == ["country", "country"]
