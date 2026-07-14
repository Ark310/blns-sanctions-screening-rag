import json

import pytest

from app.llm import LLMClient, LLMError
from models.schemas import VerdictLabel
from tests.conftest import FakeTransport


def _chat_response(content: str) -> dict:
    return {"message": {"content": content}}


def test_chat_text_sends_payload_and_returns_content():
    t = FakeTransport(_chat_response("hello"))
    c = LLMClient("http://x", "qwen3:8b", transport=t)
    out = c.chat_text("sys", "usr")
    assert out == "hello"
    assert t.calls[0]["model"] == "qwen3:8b"
    assert t.calls[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert t.calls[0]["options"]["temperature"] == 0.0


def test_chat_json_parses_valid():
    payload = json.dumps({"label": "likely_match", "tags": ["pep"]})
    t = FakeTransport(_chat_response(payload))
    c = LLMClient("http://x", "m", transport=t)
    out = c.chat_json("sys", "usr", VerdictLabel)
    assert isinstance(out, VerdictLabel)
    assert out.label == "likely_match"


def test_chat_json_retries_then_succeeds():
    bad = _chat_response("not json")
    good = _chat_response(json.dumps({"label": "unclear"}))
    t = FakeTransport([bad, good])
    c = LLMClient("http://x", "m", max_retries=2, transport=t)
    out = c.chat_json("sys", "usr", VerdictLabel)
    assert out.label == "unclear"
    assert len(t.calls) == 2


def test_chat_json_raises_after_exhausting_retries():
    t = FakeTransport([_chat_response("nope"), _chat_response("still nope"), _chat_response("bad")])
    c = LLMClient("http://x", "m", max_retries=2, transport=t)
    with pytest.raises(LLMError):
        c.chat_json("sys", "usr", VerdictLabel)
