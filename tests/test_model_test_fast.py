"""FAST model tests (/adjudicate/modeltest/fast5-<model>): at most 5 cases, the compact
prompt, a 4,096-token window, short thinking. Fakes only; a temporary SQLite history."""
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.comparison import build_comparison_trace
from app.config import Settings
from app.deps import get_deps
from app.pipeline import parse_case
from app.pipeline_model_test_fast import FAST_TESTS, MAX_CASES, NUM_CTX, adjudicate_fast_model_test
from app.prompts_model_test_fast import FAST_SYSTEM, our_country
from models.adjudication import CaseInput
from models.schemas import CaseRecord
from rag.history import HistoryStore

LISTING = "Listed Name: Maya Sharma  Country: Nepal  City: Kathmandu  "


class FakeLLM:
    def __init__(self, out=None, error=None):
        self.out, self.error, self.calls = out, error, []

    def chat_json_traced(self, system, user, schema, model=None, think=None, num_ctx=None, timeout=None):
        self.calls.append(dict(system=system, user=user, model=model, think=think, num_ctx=num_ctx))
        if self.error:
            raise self.error
        return schema.model_validate(self.out), dict(
            model=model, load_s=0.5, prompt_tokens=900, prompt_s=0.2, output_tokens=60, output_s=2.0,
            total_s=3.0, thinking="short", attempts=1)


class FakeStore:
    class _E:
        model = "fake"

        def embed(self, texts):
            return [[0.1] for _ in texts]

    embedder = _E()

    def query_embedding(self, emb, k, where=None):
        return []


@pytest.fixture
def history(tmp_path):
    h = HistoryStore(str(tmp_path / "h.db"))
    for i in range(8):
        cid = f"W{i}"
        h.upsert([CaseRecord(id=cid, document="Screened party: MAYA SHARMA, NEPAL.",
                             metadata={"verdict": "likely_not_match", "remarks": "NOT A MATCH, DIFFERENT LOCATION",
                                       "listed_name": "Maya Sharma"})],
                 names={cid: "MAYA SHARMA"},
                 alerts={cid: dict(search_fields="Name,Country", search_fields_value="MAYA SHARMA,NEPAL",
                                   entity_name="Maya Sharma", best_name=None, full_name=None, listing=LISTING,
                                   file_date=None)})
    return h


def _case(fields="Name, City, Country", value="Maya Sharma | Pokhara | Nepal"):
    return CaseInput(id="NEW", search_fields=fields, search_fields_value=value, xml_entity_name="Maya Sharma",
                     xml_listing=LISTING)


def _j(decision="CLEAR"):
    return {"decision": decision, "cited_cases": ["W0"], "confidence": 0.9, "reasoning": "r"}


def _run(key, llm, history, case=None):
    return adjudicate_fast_model_test(key, case or _case(), llm=llm, store=FakeStore(), history=history,
                                      settings=Settings(_env_file=None))


@pytest.mark.parametrize("key", list(FAST_TESTS))
def test_at_most_five_cases_and_the_small_window(history, key):
    llm = FakeLLM(_j())
    r = _run(key, llm, history)
    call = llm.calls[0]
    assert len(r.similar_whitelisted) == MAX_CASES == 5
    assert (call["model"], call["think"], call["num_ctx"]) == (FAST_TESTS[key]["model"], FAST_TESTS[key]["think"],
                                                               NUM_CTX)
    from app.prompts_model_test_fast_v2 import FAST_V2_SYSTEM
    assert call["system"] == (FAST_V2_SYSTEM if "fast5v2" in key else FAST_SYSTEM)
    assert call["user"].count("[W") == 5 and r.model_test["seconds_without_load"] == 2.5


def test_the_two_fast_setups():
    assert FAST_TESTS["fast5-gpt-oss-20b-low"]["model"] == "gpt-oss:20b"
    assert FAST_TESTS["fast5-gpt-oss-20b-low"]["think"] == "low"
    assert FAST_TESTS["fast5-qwen3-8b-nothink"]["model"] == "qwen3:8b"
    assert FAST_TESTS["fast5-qwen3-8b-nothink"]["think"] is False


def _trace(fields, value):
    c = _case(fields, value)
    return build_comparison_trace(c, parse_case(c))


def test_our_country_is_read_from_the_province_when_the_field_is_empty():
    country, note = our_country(_trace("Name, City, Province", "Asia Trading | Burnaby | British Columbia"))
    assert country == "Canada" and "province" in note


def test_a_country_field_that_disagrees_with_the_province_is_a_contradiction():
    country, note = our_country(_trace("Name, City, Province, Country", "Asia Trading | Burnaby | British Columbia | Burma"))
    assert country == "Burma" and note.startswith("CONTRADICTION")


def test_a_matching_country_field_is_no_contradiction():
    assert our_country(_trace("Name, Province, Country", "Asia Trading | BC | Canada")) == ("Canada", "")


def test_the_ai_decision_is_kept_when_python_overrides_it(history):
    # the location now matches (Kathmandu), so 'different location' fails -> a CLEAR becomes FLAG
    r = _run("fast5-qwen3-8b-nothink", FakeLLM(_j("CLEAR")), history,
             _case(value="Maya Sharma | Kathmandu | Nepal"))
    assert (r.model_test["ai_decision"], r.disposition, r.model_test["python_overrode"]) == ("CLEAR", "FLAG", True)


def test_a_failed_call_is_reported(history):
    r = _run("fast5-gpt-oss-20b-low", FakeLLM(error=RuntimeError("boom")), history)
    assert r.rule_applied == "ai_error" and "boom" in r.model_test["error"]


@dataclass
class _Deps:
    settings: object
    llm: object
    store: object
    history: object


@pytest.mark.parametrize("key", list(FAST_TESTS))
def test_one_endpoint_per_fast_setup(history, key):
    app.dependency_overrides[get_deps] = lambda: _Deps(Settings(_env_file=None), FakeLLM(_j("FLAG")), FakeStore(),
                                                       history)
    try:
        body = {"id": "A1", "search_fields": "Name, City, Country", "search_fields_value": "Maya Sharma | Pokhara | Nepal",
                "xml_entity_name": "Maya Sharma", "xml_listing": LISTING}
        j = TestClient(app).post(f"/adjudicate/modeltest/{key}", json=body).json()
        assert j["model_test"]["label"] == FAST_TESTS[key]["label"] and j["disposition"] == "FLAG"
    finally:
        app.dependency_overrides.clear()


# --- v2: cases handed to the model already judged -----------------------------------------
from app.prompts_model_test_fast_v2 import FAST_V2_SYSTEM, judge_case  # noqa: E402

_OURS_CA = dict(name="Asia Trading", country="Canada", country_note="read from the province", state="BC", city="Burnaby")
_PLACES_MM = {"country": ["Burma"], "state": ["Yangon Region"], "city": ["Bahan"]}


def _c(reasons, name=1.0, listed=1.0, past_ours="Asia Trading", past_listed=("ASIA SUN TRADING CO. LTD.",)):
    return dict(id="X", name_score=name, listed_score=listed, reasons=reasons, past_ours=past_ours,
                past_listed=list(past_listed), check={"result": "not_checkable", "checks": [], "summary": "s"})


def test_unchanged_names_keep_the_analysts_different_name_reason():
    verdict, lines = judge_case(_c([dict(reason="different name", detail="names differ", level="")]),
                                _OURS_CA, _PLACES_MM, "ASIA SUN TRADING CO. LTD.")
    assert verdict == "STILL HOLDS" and "same names the analyst already judged different" in lines[0]


def test_changed_names_are_left_to_the_model():
    verdict, lines = judge_case(_c([dict(reason="different name", detail="d", level="")], past_ours="Asia Traders"),
                                _OURS_CA, _PLACES_MM, "ASIA SUN TRADING CO. LTD.")
    assert verdict == "CAN'T TELL" and "names changed since" in lines[0]


def test_a_country_reason_fails_when_our_customer_is_now_in_the_listings_country():
    ours = dict(_OURS_CA, country="Burma", country_note="")
    verdict, _ = judge_case(_c([dict(reason="different name", detail="d", level=""),
                                dict(reason="different location", detail="BC vs Burma", level="country")]),
                            ours, _PLACES_MM, "X")
    assert verdict == "NO LONGER HOLDS"


def test_a_contradiction_on_our_side_makes_a_location_case_undecidable():
    ours = dict(_OURS_CA, country="Burma", country_note="CONTRADICTION: BC is in Canada")
    verdict, lines = judge_case(_c([dict(reason="different name", detail="d", level=""),
                                    dict(reason="different location", detail="BC vs Burma", level="country")]),
                                ours, _PLACES_MM, "X")
    assert verdict == "CAN'T TELL" and "contradicts" in lines[1]


def test_v2_endpoint_uses_its_own_prompt(history):
    llm = FakeLLM(_j())
    r = _run("fast5v2-gpt-oss-20b-low", llm, history)
    assert llm.calls[0]["system"] == FAST_V2_SYSTEM and r.model_test["prompt"] == "fast compact v2"
    assert "PAST CLEARED HITS" in r.model_test["prompt_text"]


def test_no_location_on_our_side_means_the_location_reason_is_not_confirmed():
    ours = dict(_OURS_CA, country="", country_note="", state="", city="")
    verdict, lines = judge_case(_c([dict(reason="different name", detail="d", level=""),
                                    dict(reason="different location", detail="BC vs Burma", level="country")]),
                                ours, _PLACES_MM, "ASIA SUN TRADING CO. LTD.")
    assert verdict == "NO LONGER HOLDS" and "cannot be confirmed" in lines[1]


def test_a_customer_name_holding_the_whole_listed_name_fails_the_name_reason():
    ours = dict(_OURS_CA, name="Asia Sun Trading Ltd")
    verdict, lines = judge_case(_c([dict(reason="different name", detail="d", level=""),
                                    dict(reason="different location", detail="BC vs Burma", level="country")]),
                                ours, _PLACES_MM, "ASIA SUN TRADING CO. LTD.")
    assert verdict == "NO LONGER HOLDS" and "whole listed name" in lines[0]


def test_an_unrelated_new_customer_name_is_left_to_the_model():
    ours = dict(_OURS_CA, name="Asia Trading Group Inc")
    verdict, _ = judge_case(_c([dict(reason="different name", detail="d", level=""),
                                dict(reason="different location", detail="BC vs Singapore", level="country")],
                               past_listed=["ASIA TRADING & CONSTRUCTION PTE LTD"]),
                            ours, {"country": ["Singapore"], "state": [], "city": []}, "ASIA TRADING & CONSTRUCTION PTE LTD")
    assert verdict == "CAN'T TELL"


def test_an_open_business_reason_does_not_block_still_holds():
    verdict, _ = judge_case(_c([dict(reason="different business", detail="souvenirs vs construction", level=""),
                                dict(reason="different location", detail="Canada vs Singapore", level="country")],
                               past_ours="Asia Traders"),
                            _OURS_CA, {"country": ["Singapore"], "state": [], "city": []}, "ASIA SUN TRADING CO. LTD.")
    assert verdict == "STILL HOLDS"


def test_v2_flags_a_contradiction_on_our_side_without_an_ai_call(history):
    llm = FakeLLM(_j("CLEAR"))
    r = _run("fast5v2-gpt-oss-20b-low", llm, history,
             _case("Name, City, Province, Country", "Maya Sharma | Pokhara | Ontario | Nepal"))
    assert (r.disposition, r.rule_applied, llm.calls) == ("FLAG", "our_side_contradicts_itself", [])
    assert r.model_test["ai_called"] is False


def test_v2_flags_without_ai_when_every_case_no_longer_holds(history):
    # Kathmandu, Nepal: the location now matches, so every case NO LONGER HOLDS
    llm = FakeLLM(_j("CLEAR"))
    r = _run("fast5v2-gpt-oss-20b-low", llm, history, _case(value="Maya Sharma | Kathmandu | Nepal"))
    assert (r.disposition, r.rule_applied, llm.calls) == ("FLAG", "all_cases_no_longer_hold", [])


def test_burma_and_myanmar_are_the_same_country_in_the_location_check():
    from app.prompts_model_test_fast_v2 import same_country
    assert same_country("Myanmar", "Burma") and same_country("Burma", "MYANMAR")
    assert not same_country("Canada", "Burma")


def test_dotted_province_abbreviations_are_read():
    country, note = our_country(_trace("Name, City, Province", "Asia Trading | Vancouver | B.C."))
    assert country == "Canada"


def test_a_low_score_is_not_cleared_when_our_customer_is_in_the_listings_country(history):
    # weaker name (0.65+), country Nepal = the listing's: goes on to the cases, not cleared on score
    llm = FakeLLM(_j("FLAG"))
    r = _run("fast5v2-gpt-oss-20b-low", llm, history, _case(value="Maya Sharmaa Devi | Pokhara | Nepal"))
    assert r.rule_applied != "score_below_threshold" or r.comparison_trace.deterministic_score >= 0.80


def test_a_rename_into_the_listed_name_fails_every_case():
    ours = dict(_OURS_CA, name="Ian Carlow")
    verdict, lines = judge_case(_c([dict(reason="different date of birth", detail="d", level="")],
                                   past_ours="Dr Ian Carlow Inc", past_listed=["Ian Carlow"]),
                                ours, _PLACES_MM, "Ian Carlow")
    assert verdict == "NO LONGER HOLDS" and "whole listed name" in lines[0]


def test_same_customer_same_listing_keeps_the_analysts_dob_and_business_points():
    c = _c([dict(reason="different date of birth", detail="1963", level=""),
            dict(reason="different business", detail="IT consultant", level="")],
           past_ours="Wei Tang", past_listed=["Wei TANG"])
    c["past_fields"] = {"street": "1200-10000 100 Ave", "postcode": "V3T 0A1"}
    verdict, lines = judge_case(c, dict(_OURS_CA, name="Wei Tang", dob="", ids={"postcode": "V3T0A1"}), _PLACES_MM,
                                "Wei TANG")
    assert verdict == "STILL HOLDS" and all("HOLDS" in x for x in lines) and "postcode" in lines[0]


def test_the_same_name_without_a_matching_identifier_is_not_assumed_the_same_customer():
    c = _c([dict(reason="different date of birth", detail="1963", level="")],
           past_ours="Ian Carlow", past_listed=["Ian Carlow"])
    c["past_fields"] = {"street": "12 Other Rd", "postcode": "V1A 1A1"}
    verdict, lines = judge_case(c, dict(_OURS_CA, name="Ian Carlow", dob="", ids={"street": "4600 Lakeview Blvd"}),
                                _PLACES_MM, "Ian Carlow")
    assert verdict == "CAN'T TELL" and "different customer with the same name" in lines[0]


def test_a_company_is_the_same_customer_on_name_and_country():
    c = _c([dict(reason="different business", detail="legitimate US company", level="")],
           past_ours="Pacific Financial Services LLC", past_listed=["Pacific Financial Group"])
    c["past_fields"] = {"street": "200 Harbour Blvd", "country": "United States"}
    ours = dict(_OURS_CA, name="Pacific Financial Services", country="United States", company=True,
                ids={"country": "United States", "state": "Alabama"})
    verdict, lines = judge_case(c, ours, {"country": ["Canada"], "state": ["ON"], "city": ["Toronto"]},
                                "Pacific Financial Group")
    assert verdict == "STILL HOLDS" and "country United States" in lines[0]


def test_a_person_is_not_the_same_customer_on_country_alone():
    c = _c([dict(reason="different date of birth", detail="1963", level="")],
           past_ours="Ian Carlow", past_listed=["Ian Carlow"])
    c["past_fields"] = {"street": "12 Other Rd", "country": "Canada"}
    ours = dict(_OURS_CA, name="Ian Carlow", dob="", company=False, ids={"country": "Canada"})
    verdict, _ = judge_case(c, ours, _PLACES_MM, "Ian Carlow")
    assert verdict == "CAN'T TELL"


def test_the_listing_country_is_read_from_its_province():
    from app.prompts_model_test_fast_v2 import province_country
    assert province_country("ON") == "Canada" and province_country("B.C.") == "Canada"
    assert province_country("Texas") == "United States" and province_country("Yangon Region") == ""


def test_a_new_dob_matching_the_listing_fails_the_dob_reason():
    verdict, lines = judge_case(_c([dict(reason="different date of birth", detail="1963", level="")],
                                   past_ours="Wei Tang", past_listed=["Wei TANG"]),
                                dict(_OURS_CA, name="Wei Tang", dob="11/15/1978"), _PLACES_MM, "Wei TANG",
                                ["1978-11-XX"])
    assert verdict == "NO LONGER HOLDS" and "now matches the listed DOB" in lines[0]


def test_same_customer_same_listing_with_no_listed_location_keeps_the_location_reason():
    c = _c([dict(reason="different location", detail="different country", level="country")],
           past_ours="Yu Weng Wen", past_listed=["WEN Weng"])
    c["past_fields"] = {"street": "8600 160A Street"}
    verdict, lines = judge_case(c, dict(_OURS_CA, name="Yu Weng Wen", ids={"street": "8600 160A Street"}),
                                {"country": [], "state": [], "city": []}, "WEN Weng")
    assert verdict == "STILL HOLDS" and "listing still gives no" in lines[0]
