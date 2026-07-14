# package marker
import pytest


class FakeTransport:
    """Stand-in for the Ollama HTTP transport used by LLMClient/Embedder.

    Constructed with a list of response dicts (or a single dict); each call
    pops the next queued response. Records every payload it received.
    """

    def __init__(self, responses):
        if isinstance(responses, dict):
            responses = [responses]
        self._responses = list(responses)
        self.calls = []

    def __call__(self, payload):
        self.calls.append(payload)
        if len(self._responses) == 1:
            return self._responses[0]
        return self._responses.pop(0)


class FakeEmbedder:
    """Deterministic offline embedder: maps text length + char sum to a vector."""

    def __init__(self, dim=8):
        self.dim = dim

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            s = sum(ord(c) for c in t)
            out.append([float((s + i) % 97) / 97.0 for i in range(self.dim)])
        return out


@pytest.fixture
def fake_transport_factory():
    return FakeTransport


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
