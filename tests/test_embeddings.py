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


def test_embed_chunks_large_batches_into_batch_size_slices():
    responses = [
        {"embeddings": [[1.0], [2.0]]},
        {"embeddings": [[3.0], [4.0]]},
        {"embeddings": [[5.0]]},
    ]
    t = FakeTransport(responses)
    e = Embedder("http://x", "bge-m3", transport=t, batch_size=2)
    out = e.embed(["a", "b", "c", "d", "e"])
    assert out == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert len(t.calls) == 3
    assert t.calls[0]["input"] == ["a", "b"]
    assert t.calls[1]["input"] == ["c", "d"]
    assert t.calls[2]["input"] == ["e"]


def test_embed_empty_list_returns_empty_without_transport_call():
    t = FakeTransport({"embeddings": []})
    e = Embedder("http://x", "bge-m3", transport=t)
    out = e.embed([])
    assert out == []
    assert t.calls == []
