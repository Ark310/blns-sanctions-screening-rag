from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.ollama_base_url == "http://127.0.0.1:11434"
    assert s.llm_model == "qwen3:8b"
    assert s.embed_model == "bge-m3"
    assert s.collection_name == "blns_history"
    assert s.top_k == 5
    assert s.llm_temperature == 0.0
    assert s.api_key is None


def test_env_override(monkeypatch):
    monkeypatch.setenv("BLNS_TOP_K", "9")
    monkeypatch.setenv("BLNS_LLM_MODEL", "qwen3:14b")
    s = Settings(_env_file=None)
    assert s.top_k == 9
    assert s.llm_model == "qwen3:14b"
