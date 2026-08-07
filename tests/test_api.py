from dataclasses import dataclass

from fastapi.testclient import TestClient

from app.api import app
from app.deps import get_deps
from app.config import Settings
from models.adjudication import AdjudicationResult, MatchQuality
from models.schemas import RetrievedCase


class FakeStore:
    def stats(self):
        return {"count": 3, "collection": "blns_history"}
    def query(self, text, k, where=None):
        return [RetrievedCase(id="11", document="past case doc", distance=0.3,
                              metadata={"verdict": "pep"})]


class FakeLLM:
    def chat_json(self, system, user, schema):
        # only used if a test drives /adjudicate through the real pipeline;
        # here we override the pipeline instead (see below), so unused.
        raise AssertionError("LLM should not be called in these tests")


@dataclass
class FakeDeps:
    settings: object
    llm: object
    store: object


def _client(monkeypatch, adjudicate_result=None):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=FakeLLM(), store=FakeStore())
    app.dependency_overrides[get_deps] = lambda: deps
    if adjudicate_result is not None:
        import app.api as api_mod
        monkeypatch.setattr(api_mod, "adjudicate",
                            lambda case, *, llm, store, settings: adjudicate_result)
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_health(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "corpus_count": 3}


def test_corpus_stats(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/corpus/stats")
    assert r.status_code == 200
    assert r.json()["count"] == 3


def test_search(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/search", params={"q": "tax evasion", "k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body[0]["id"] == "11" and body[0]["verdict"] == "pep"


def test_adjudicate(monkeypatch):
    mq = MatchQuality(level="Low", is_match=False, rationale="not same entity")
    result = AdjudicationResult(id="X1", disposition="CLEAR", confidence=0.9,
                               match_quality=mq, rationale="cleared", trace=[])
    client = _client(monkeypatch, adjudicate_result=result)
    r = client.post("/adjudicate", json={"id": "X1", "xml_entity_name": "Acme"})
    assert r.status_code == 200
    assert r.json()["disposition"] == "CLEAR"


def test_api_key_enforced(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None, api_key="test-key"),
                    llm=FakeLLM(), store=FakeStore())
    app.dependency_overrides[get_deps] = lambda: deps
    client = TestClient(app)
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"X-API-Key": "test-key"}).status_code == 200


def test_api_key_enforced_on_all_routes(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None, api_key="test-key"),
                    llm=FakeLLM(), store=FakeStore())
    app.dependency_overrides[get_deps] = lambda: deps
    client = TestClient(app)

    # Without the header, every route is rejected.
    assert client.get("/search", params={"q": "x", "k": 1}).status_code == 401
    assert client.get("/corpus/stats").status_code == 401
    assert client.post("/adjudicate", json={"id": "X1", "xml_entity_name": "Acme"}).status_code == 401


def test_api_key_correct_allows_adjudicate(monkeypatch):
    mq = MatchQuality(level="Low", is_match=False, rationale="not same entity")
    result = AdjudicationResult(id="X1", disposition="CLEAR", confidence=0.9,
                               match_quality=mq, rationale="cleared", trace=[])
    deps = FakeDeps(settings=Settings(_env_file=None, api_key="test-key"),
                    llm=FakeLLM(), store=FakeStore())
    app.dependency_overrides[get_deps] = lambda: deps
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate",
                        lambda case, *, llm, store, settings: result)
    client = TestClient(app)
    r = client.post("/adjudicate", json={"id": "X1", "xml_entity_name": "Acme"},
                    headers={"X-API-Key": "test-key"})
    assert r.status_code == 200
    assert r.json()["disposition"] == "CLEAR"


def test_adjudicate_accepts_list(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    r = client.post("/adjudicate", json=[{"id": "a"}, {"id": "b"}])
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and [x["id"] for x in body] == ["a", "b"]


def test_adjudicate_single_still_returns_single(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    r = client.post("/adjudicate", json={"id": "solo"})
    assert r.status_code == 200
    assert isinstance(r.json(), dict) and r.json()["id"] == "solo"


def test_adjudicate_list_isolates_per_item_errors(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    def flaky(case, *, llm, store, settings):
        if case.id == "bad":
            raise RuntimeError("boom")
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, rationale="ok", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate", flaky)
    client = TestClient(app)
    r = client.post("/adjudicate", json=[{"id": "ok1"}, {"id": "bad"}, {"id": "ok2"}])
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 3
    bad = next(x for x in body if x["id"] == "bad")
    assert bad["disposition"] == "REVIEW" and bad["confidence"] == 0.0


def test_adjudicate_fast_single_and_list(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate_merged", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    # single
    r = client.post("/adjudicate/fast", json={"id": "solo"})
    assert r.status_code == 200 and isinstance(r.json(), dict) and r.json()["id"] == "solo"
    # list
    r = client.post("/adjudicate/fast", json=[{"id": "a"}, {"id": "b"}])
    assert r.status_code == 200 and [x["id"] for x in r.json()] == ["a", "b"]


def test_adjudicate_list_rejects_oversized_batch():
    from app.api import MAX_BATCH
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    client = TestClient(app)
    r = client.post("/adjudicate", json=[{"id": str(i)} for i in range(MAX_BATCH + 1)])
    assert r.status_code == 413
    app.dependency_overrides.clear()


def test_openapi_shows_single_and_batch_examples():
    schema = app.openapi()
    for path in ["/adjudicate", "/adjudicate/fast"]:
        ex = schema["paths"][path]["post"]["requestBody"]["content"]["application/json"]["examples"]
        assert set(ex.keys()) == {"single", "batch"}


def test_hybrid_endpoint_is_gone():
    assert "/adjudicate/hybrid" not in app.openapi()["paths"]
