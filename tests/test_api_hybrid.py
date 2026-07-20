from dataclasses import dataclass
from fastapi.testclient import TestClient

from app.api import app
from app.deps import get_deps
from app.config import Settings
from models.adjudication import AdjudicationResult, MatchQuality


@dataclass
class FakeDeps:
    settings: object
    llm: object
    store: object


def teardown_function():
    app.dependency_overrides.clear()


def test_hybrid_endpoint_returns_result(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    result = AdjudicationResult(id="H1", disposition="CLEAR", confidence=0.9,
                               match_quality=mq, risk=None, rationale="c", trace=["blocking: none"])
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate_hybrid",
                        lambda case, overrides, *, llm, store, settings: result)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid",
                    json={"case": {"id": "H1", "xml_entity_name": "Acme"},
                          "prompts": {"match_quality": "custom"}})
    assert r.status_code == 200
    assert r.json()["disposition"] == "CLEAR"


def test_hybrid_endpoint_defaults_prompts(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    captured = {}
    import app.api as api_mod
    def fake(case, overrides, *, llm, store, settings):
        captured["ov"] = overrides
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, risk=None, rationale="c", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate_hybrid", fake)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid", json={"case": {"id": "H2"}})
    assert r.status_code == 200
    assert captured["ov"].match_quality is None       # defaults when omitted


def test_hybrid_accepts_batch_with_shared_prompts(monkeypatch):
    from dataclasses import dataclass
    @dataclass
    class FakeDeps2:
        settings: object
        llm: object
        store: object
    deps = FakeDeps2(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    seen = []
    import app.api as api_mod
    def fake(case, prompts, *, llm, store, settings):
        seen.append((case.id, prompts.match_quality))
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, rationale="c", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate_hybrid", fake)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid",
                    json={"prompts": {"match_quality": "SHARED RULE"},
                          "cases": [{"id": "h1"}, {"id": "h2"}]})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and [x["id"] for x in body] == ["h1", "h2"]
    assert seen == [("h1", "SHARED RULE"), ("h2", "SHARED RULE")]   # shared prompts applied to each
    app.dependency_overrides.clear()


def test_hybrid_single_still_works(monkeypatch):
    from dataclasses import dataclass
    @dataclass
    class FakeDeps2:
        settings: object
        llm: object
        store: object
    deps = FakeDeps2(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate_hybrid",
                        lambda case, prompts, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid", json={"case": {"id": "solo"}, "prompts": {}})
    assert r.status_code == 200
    assert isinstance(r.json(), dict) and r.json()["id"] == "solo"
    app.dependency_overrides.clear()


def test_hybrid_batch_isolates_per_item_errors(monkeypatch):
    from dataclasses import dataclass
    @dataclass
    class FakeDeps3:
        settings: object
        llm: object
        store: object
    deps = FakeDeps3(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    def flaky(case, prompts, *, llm, store, settings):
        if case.id == "bad":
            raise RuntimeError("boom")
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, rationale="ok", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate_hybrid", flaky)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid",
                    json={"prompts": {}, "cases": [{"id": "ok1"}, {"id": "bad"}, {"id": "ok2"}]})
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 3
    bad = next(x for x in body if x["id"] == "bad")
    assert bad["disposition"] == "REVIEW" and bad["confidence"] == 0.0
    app.dependency_overrides.clear()


def test_hybrid_batch_rejects_oversized():
    from dataclasses import dataclass
    from app.api import MAX_BATCH
    @dataclass
    class FakeDeps4:
        settings: object
        llm: object
        store: object
    deps = FakeDeps4(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid",
                    json={"prompts": {}, "cases": [{"id": str(i)} for i in range(MAX_BATCH + 1)]})
    assert r.status_code == 413
    app.dependency_overrides.clear()
