from rag.embeddings import Embedder
from tests.conftest import FakeTransport


def test_embed_batch():
    t = FakeTransport({"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    e = Embedder("http://x", "bge-m3", transport=t)
    out = e.embed(["a", "b"])
    assert out == [[0.1, 0.2], [0.3, 0.4]]
    assert t.calls[0]["model"] == "bge-m3"
    assert t.calls[0]["input"] == ["a", "b"]


def test_embed_single_string_wrapped():
    t = FakeTransport({"embeddings": [[0.5, 0.6]]})
    e = Embedder("http://x", "bge-m3", transport=t)
    out = e.embed("hello")
    assert out == [[0.5, 0.6]]
    assert t.calls[0]["input"] == ["hello"]
