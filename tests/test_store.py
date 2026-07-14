# package marker
from models.schemas import CaseRecord
from rag.store import CorpusStore


def _store(tmp_path, embedder):
    return CorpusStore(str(tmp_path / "chroma"), "test_coll", embedder)


def test_upsert_and_count(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    recs = [
        CaseRecord(id="1", document="tax evasion company costa rica", metadata={"verdict": "likely_not_match"}),
        CaseRecord(id="2", document="pep arts institute germany", metadata={"verdict": "likely_match"}),
    ]
    summary = s.upsert(recs)
    assert summary.upserted == 2
    assert s.stats()["count"] == 2


def test_upsert_is_idempotent(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    rec = CaseRecord(id="1", document="same doc", metadata={})
    s.upsert([rec])
    s.upsert([rec])
    assert s.stats()["count"] == 1


def test_query_returns_records(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    s.upsert([
        CaseRecord(id="1", document="tax evasion costa rica", metadata={"verdict": "likely_not_match"}),
        CaseRecord(id="2", document="pep germany", metadata={"verdict": "likely_match"}),
    ])
    results = s.query("tax evasion costa rica", k=2)
    assert len(results) == 2
    ids = {r.id for r in results}
    assert ids == {"1", "2"}
    assert all(isinstance(r.distance, float) for r in results)


def test_upsert_empty(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    assert s.upsert([]).upserted == 0


def test_empty_metadata_round_trip(tmp_path, fake_embedder):
    """Regression test: empty dict metadata should round-trip through upsert/query."""
    s = _store(tmp_path, fake_embedder)
    rec = CaseRecord(id="1", document="test document for empty metadata", metadata={})
    s.upsert([rec])
    results = s.query("test document for empty metadata", k=1)
    assert len(results) == 1
    assert results[0].metadata == {}
    assert isinstance(results[0].metadata, dict)
