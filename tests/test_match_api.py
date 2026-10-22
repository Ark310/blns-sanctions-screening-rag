"""POST /whitelist/add, GET /whitelist/{ClientID}/{Unique_ID}, POST /match/local and /match/groq:
the client's own column names, ClientID required (MISSING_CLIENT_ID), records replaced by
ClientID + Unique_ID, matching only within a client, and GROQ_LIMIT_REACHED. AI and embeddings faked."""
import pytest
from fastapi.testclient import TestClient

from app import ai_review, gateway2, groq_ai, wl_db
from app.api import app
from app.config import Settings
from app.deps import get_deps
from app.screened import parse_screened
from tests.test_ai_review import answer, fake_chat, rationale
from tests.test_gateway2 import fake_embed

FIELDS = "Beneficiary Name,Beneficiary Country,Beneficiary City,Beneficiary Province"
LISTING = ("Entity Name: JON EWYLER Reference No.:12345 Reason: SDGT Notes:Program: SDGT "
           "Address Information ---------- Address Type: Unknown City: Pico Country: Panama")
RECORD = dict(ClientID="1", Unique_ID="1", Screened_Fields=FIELDS, Screened_Values="Jon Ewyler,Canada,Toronto,Ontario",
              Database_Screened="OFAC SDN.BDF", Screened_Date="6/12/2014 2:00:00 PM", Matched_Details=LISTING,
              Analyst_Allow_Reasoning="Different country and city than the listing.")
ALERT = {k: v for k, v in RECORD.items() if k != "Analyst_Allow_Reasoning"} | {"Unique_ID": "9001"}


class FakeDeps:
    def __init__(self):
        self.settings = Settings(_env_file=None, groq_api_key="test-key")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(wl_db, "DB_PATH", tmp_path / "whitelist.db")
    monkeypatch.setattr(gateway2, "ollama_embedder", lambda cfg: fake_embed)
    monkeypatch.setattr(ai_review, "ollama_chat", lambda cfg: fake_chat(answer(case_id="1", rationales=[])))
    app.dependency_overrides[get_deps] = lambda: FakeDeps()
    yield TestClient(app)
    app.dependency_overrides.clear()


def _ai(monkeypatch, reply):
    monkeypatch.setattr(ai_review, "ollama_chat", lambda cfg: fake_chat(reply))


# --------------------------------------------------------------- whitelist ---
def test_add_single_and_batch_then_get(client):
    r = client.post("/whitelist/add", json=RECORD).json()
    assert (r["added"], r["replaced"]) == (1, 0)
    r = client.post("/whitelist/add", json=[RECORD | {"Unique_ID": "2"}, RECORD | {"Unique_ID": "3"}]).json()
    assert r["added"] == 2
    got = client.get("/whitelist/1/2").json()
    assert got["Analyst_Allow_Reasoning"] == RECORD["Analyst_Allow_Reasoning"] and got["Matched_Details"] == LISTING


def test_same_client_and_unique_id_replaces(client):
    client.post("/whitelist/add", json=RECORD)
    r = client.post("/whitelist/add", json=RECORD | {"Analyst_Allow_Reasoning": "corrected"}).json()
    assert (r["added"], r["replaced"], r["records"][0]["status"]) == (0, 1, "replaced")
    assert client.get("/whitelist/1/1").json()["Analyst_Allow_Reasoning"] == "corrected"


def test_same_unique_id_other_client_is_another_record(client):
    client.post("/whitelist/add", json=[RECORD, RECORD | {"ClientID": "2"}])
    assert client.get("/whitelist/1/1").status_code == 200 and client.get("/whitelist/2/1").status_code == 200


def test_unknown_record_is_404(client):
    r = client.get("/whitelist/1/404")
    assert r.status_code == 404 and r.json()["error_code"] == "NOT_FOUND"


def test_replacing_listing_rebuilds_its_embeddings(client, tmp_path):
    client.post("/whitelist/add", json=RECORD)
    con = wl_db.connect()
    gateway2.embed_missing(con, fake_embed, gateway2.Gateway2Config(), "1")
    assert con.execute("SELECT COUNT(*) FROM WL_Payload_Chunks").fetchone()[0] > 0
    with con:
        wl_db.upsert(con, RECORD | {"Matched_Details": LISTING + " Notes: updated"})
    assert con.execute("SELECT COUNT(*) FROM WL_Payload_Chunks").fetchone()[0] == 0


# ------------------------------------------------------------------ errors ---
@pytest.mark.parametrize("path", ["/whitelist/add", "/match/local", "/match/groq"])
@pytest.mark.parametrize("bad", [{k: v for k, v in RECORD.items() if k != "ClientID"}, RECORD | {"ClientID": "  "},
                                 RECORD | {"ClientID": None}])
def test_missing_client_id_is_its_own_error(client, path, bad):
    r = client.post(path, json=bad)
    assert r.status_code == 400 and r.json()["error_code"] == "MISSING_CLIENT_ID"
    assert "ClientID is required" in r.json()["message"]


def test_missing_client_id_in_a_batch_names_the_record(client):
    r = client.post("/match/local", json=[ALERT, {k: v for k, v in ALERT.items() if k != "ClientID"}])
    assert r.status_code == 400 and "record 1" in r.json()["message"]


def test_other_missing_field_is_invalid_request(client):
    r = client.post("/match/local", json={k: v for k, v in ALERT.items() if k != "Matched_Details"})
    assert r.status_code == 422 and r.json()["error_code"] == "INVALID_REQUEST"


def test_numbers_accepted_for_ids(client):
    assert client.post("/whitelist/add", json=RECORD | {"ClientID": 1, "Unique_ID": 7}).json()["added"] == 1
    assert client.get("/whitelist/1/7").status_code == 200


# ------------------------------------------------------------------- match ---
def test_exact_repeat_cleared_with_its_reasoning(client):
    client.post("/whitelist/add", json=RECORD)
    [r] = client.post("/match/local", json=ALERT | {"Screened_Values": " jon  ewyler ,CANADA,Toronto,Ontario"}).json()
    assert (r["disposition"], r["rule"], r["repeat_of"], r["Unique_ID"]) == ("CLEAR", "exact_repeat_whitelisted", ["1"], "9001")
    assert r["precedent_reasoning"] == RECORD["Analyst_Allow_Reasoning"]


def test_score_below_threshold_cleared(client):
    # name 1.00, Canada vs Panama -0.25, Toronto vs Pico -0.01 = 0.74
    [r] = client.post("/match/local", json=ALERT).json()
    assert (r["disposition"], r["rule"], r["score"]) == ("CLEAR", "score_below_threshold", 0.74)


def test_no_similar_whitelisted_reviewed(client):
    [r] = client.post("/match/local", json=ALERT | {"Screened_Values": "Jon Ewyler,Panama,Pico,Pico"}).json()
    assert (r["disposition"], r["rule"]) == ("REVIEW", "no_similar_whitelisted")


NO_DETAILS = " Entity Details NOT AVAILABLE"


def test_no_listing_details_reviewed_unless_exact_repeat(client):
    [r] = client.post("/match/local", json=ALERT | {"Matched_Details": NO_DETAILS}).json()
    assert (r["disposition"], r["rule"]) == ("REVIEW", "no_listing_details")
    client.post("/whitelist/add", json=RECORD | {"Matched_Details": NO_DETAILS})
    [r] = client.post("/match/local", json=ALERT | {"Matched_Details": NO_DETAILS}).json()
    assert (r["disposition"], r["rule"]) == ("CLEAR", "exact_repeat_whitelisted")


# Whitelisted: customer in Lima, listing in Pico (both Panama). New alert: same, now with a
# province, so not an exact repeat.
WL_LIMA = RECORD | {"Screened_Values": "Jon Ewyler,Panama,Lima,Lima", "Analyst_Allow_Reasoning": "Different city."}
NEW_LIMA = ALERT | {"Unique_ID": "9002", "Screened_Values": "Jon Ewyler,Panama,Lima,Panama Oeste"}


def test_ai_applicable_clears_citing_the_record_and_its_reasoning(client, monkeypatch):
    _ai(monkeypatch, answer(case_id="1", rationales=[rationale("LOCATION_MISMATCH")], confidence=93))
    client.post("/whitelist/add", json=WL_LIMA)
    [r] = client.post("/match/local", json=NEW_LIMA).json()
    assert (r["disposition"], r["rule"], r["precedent"], r["confidence"]) == (
        "CLEAR", "prior_adjudication_applicable", "1", 0.93)
    assert r["precedent_reasoning"] == "Different city." and r["ai_calls"] == 1
    assert r["ai_review"]["reviews"][0]["Analyst_Allow_Reasoning"] == "Different city."
    assert r["model"].startswith("local")


def test_ai_not_applicable_flagged(client, monkeypatch):
    _ai(monkeypatch, answer(decision="PRIOR_ADJUDICATION_NOT_APPLICABLE", case_id="1",
                            rationales=[rationale("LOCATION_MISMATCH")]))
    client.post("/whitelist/add", json=WL_LIMA)
    [r] = client.post("/match/local", json=NEW_LIMA).json()
    assert (r["disposition"], r["rule"]) == ("FLAG", "prior_adjudication_not_applicable")


def test_other_clients_whitelist_never_used(client, monkeypatch):
    _ai(monkeypatch, answer(case_id="1", rationales=[rationale("LOCATION_MISMATCH")]))
    client.post("/whitelist/add", json=[WL_LIMA | {"ClientID": "2"}, RECORD | {"ClientID": "2"}])
    [r] = client.post("/match/local", json=NEW_LIMA).json()
    assert (r["disposition"], r["rule"]) == ("REVIEW", "no_similar_whitelisted")
    [r] = client.post("/match/local", json=ALERT | {"Screened_Values": RECORD["Screened_Values"]}).json()
    assert r["rule"] != "exact_repeat_whitelisted"


# -------------------------------------------------------------------- groq ---
class _Resp:
    def __init__(self, status, body=None, headers=None, text=""):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, text

    def json(self):
        return self._body


def _groq(monkeypatch, responses):
    calls = []

    def post(url, **kw):
        calls.append(kw)
        return responses.pop(0)
    real = groq_ai.groq_chat
    monkeypatch.setattr(groq_ai, "groq_chat", lambda cfg=None, settings=None, post=None: real(cfg, settings, post=post_fn))
    post_fn = post
    return calls


def _ok(reply):
    return _Resp(200, {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 2000, "completion_tokens": 800}})


def test_groq_match_uses_groq_and_prices_the_call(client, monkeypatch):
    calls = _groq(monkeypatch, [_ok(answer(case_id="1", rationales=[rationale("LOCATION_MISMATCH")]))])
    client.post("/whitelist/add", json=WL_LIMA)
    [r] = client.post("/match/groq", json=NEW_LIMA).json()
    assert r["disposition"] == "CLEAR" and r["model"].startswith("groq") and len(calls) == 1
    assert calls[0]["json"]["model"] == "qwen/qwen3.8-27b"
    assert r["cost_usd"] == pytest.approx((2000 * 0.80 + 800 * 4.00) / 1e6)


def test_groq_daily_limit_is_its_own_error_with_what_was_done(client, monkeypatch):
    _groq(monkeypatch, [_Resp(429, headers={"retry-after": "3600"}, text="Rate limit reached: tokens per day")])
    client.post("/whitelist/add", json=WL_LIMA)
    r = client.post("/match/groq", json=[ALERT, NEW_LIMA, NEW_LIMA | {"Unique_ID": "9003"}])
    body = r.json()
    assert r.status_code == 429 and body["error_code"] == "GROQ_LIMIT_REACHED" and body["message"] == "Groq limit reached"
    assert [c["Unique_ID"] for c in body["completed"]] == ["9001"]          # cleared by score, no AI needed
    assert body["not_run"] == ["9002", "9003"]


def test_groq_without_a_key_is_not_configured(client, monkeypatch):
    monkeypatch.setattr(groq_ai, "groq_key", lambda settings=None: (_ for _ in ()).throw(groq_ai.GroqNotConfigured("no key")))
    r = client.post("/match/groq", json=ALERT)
    assert r.status_code == 503 and r.json()["error_code"] == "GROQ_NOT_CONFIGURED"


# ---------------------------------------------------------- screened fields ---
def test_screened_fields_parsed():
    assert parse_screened(FIELDS, "ACME LTD,Canada,Toronto,Ontario") == dict(
        name="ACME LTD", entity_type=None, dob=None, country="Canada", state="Ontario", city="Toronto",
        identification=None)
    p = parse_screened("First Name,Last Name,Initial,Street Address,Country,City",
                       "JANE,DOE,Q,12 MAIN ST, UNIT 4,Canada,Toronto")        # a comma inside the street
    assert (p["name"], p["entity_type"], p["country"], p["city"]) == ("JANE Q DOE", "Individual", "Canada", "Toronto")
    assert parse_screened("Beneficiary Bank Name,Beneficiary Bank Country", "HSBC,UK")["entity_type"] == "Organization"
