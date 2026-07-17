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
