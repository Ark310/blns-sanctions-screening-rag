"""Cross-module integration: the real Embedder wired into a real CorpusStore.

Locks the embed-chunk -> store-upsert contract across rag/embeddings.py and
rag/store.py together (each module's own unit tests only exercise it in
isolation via FakeEmbedder / a mocked embedder).
"""
from models.schemas import CaseRecord
from rag.embeddings import Embedder
from rag.store import CorpusStore


def test_embedder_and_store_integration(tmp_path, fake_transport_factory):
    # 3 records with batch_size=2 -> upsert chunks embed calls as [2, 1].
    # Then one more embed call (1 input) for the query.
    responses = [
        {"embeddings": [[0.10, 0.20], [0.30, 0.40]]},
        {"embeddings": [[0.50, 0.60]]},
        {"embeddings": [[0.10, 0.20]]},
    ]
    transport = fake_transport_factory(responses)
    embedder = Embedder("http://fake-ollama", "fake-embed-model", transport=transport, batch_size=2)
    store = CorpusStore(str(tmp_path / "chroma"), "integration_coll", embedder)

    records = [
        CaseRecord(id="1", document="alpha case document about tax evasion", metadata={}),
        CaseRecord(id="2", document="beta case document about pep exposure", metadata={}),
        CaseRecord(id="3", document="gamma case document about sanctions", metadata={}),
    ]
    summary = store.upsert(records)
    assert summary.upserted == 3
    assert store.stats()["count"] == 3

    results = store.query("alpha case document about tax evasion", k=3)
    assert len(results) == 3
    assert len(transport.calls) == 3
