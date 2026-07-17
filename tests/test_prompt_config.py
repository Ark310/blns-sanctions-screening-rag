import json

from app.prompt_config import load_hybrid_prompt_config, VALID_STEPS


def test_missing_or_empty_path_returns_empty():
    assert load_hybrid_prompt_config(None) == {}
    assert load_hybrid_prompt_config("") == {}
    assert load_hybrid_prompt_config("does/not/exist.json") == {}


def test_loads_valid_keys_only(tmp_path):
    p = tmp_path / "hp.json"
    p.write_text(json.dumps({
        "match_quality": "custom match",
        "final_disposition": "custom final",
        "bogus_key": "ignored",
        "risk_classification": 123,   # non-string ignored
    }), encoding="utf-8")
    cfg = load_hybrid_prompt_config(str(p))
    assert cfg == {"match_quality": "custom match", "final_disposition": "custom final"}
    assert set(cfg).issubset(set(VALID_STEPS))


def test_malformed_json_returns_empty(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{ not valid json", encoding="utf-8")
    assert load_hybrid_prompt_config(str(p)) == {}
