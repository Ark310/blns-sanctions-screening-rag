import logging

import chromadb
from chromadb.config import Settings

from models.schemas import CaseRecord, RetrievedCase, UpsertSummary

# chromadb 0.5.x attempts product telemetry (PostHog) on client/collection ops.
# We disable it via Settings(anonymized_telemetry=False), but that version still
# emits a noisy "Failed to send telemetry event" error (a posthog capture()
# signature mismatch that raises before any network call). Silence its logger so
# the offline pipeline's output stays clean.
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)


class CorpusStore:
    """On-disk Chroma collection with externally-computed embeddings."""

    def __init__(self, chroma_dir, collection_name, embedder):
        self.client = chromadb.PersistentClient(
            path=chroma_dir, settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder

    def upsert(self, records: list[CaseRecord]) -> UpsertSummary:
        if not records:
            return UpsertSummary(upserted=0)
        # Dedupe by id within this batch, keeping the LAST occurrence (and
        # its order), so a caller accidentally passing duplicate ids in one
        # call doesn't trip Chroma's DuplicateIDError.
        deduped: dict[str, CaseRecord] = {}
        for r in records:
            deduped[r.id] = r
        records = list(deduped.values())
        embeddings = self.embedder.embed([r.document for r in records])
        # Chroma requires metadata to be None or non-empty dict, not empty dict
        metadatas = []
        for r in records:
            if r.metadata:
                metadatas.append(r.metadata)
            else:
                metadatas.append(None)
        self.collection.upsert(
            ids=[r.id for r in records],
            embeddings=embeddings,
            documents=[r.document for r in records],
            metadatas=metadatas,
        )
        return UpsertSummary(upserted=len(records))

    def query(self, text, k, where=None) -> list[RetrievedCase]:
        return self.query_embedding(self.embedder.embed([text])[0], k, where=where)

    def query_embedding(self, emb, k, where=None) -> list[RetrievedCase]:
        """Nearest cases to an already-computed embedding (used with a cache)."""
        res = self.collection.query(
            query_embeddings=[emb], n_results=k, where=where
        )
        out: list[RetrievedCase] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for i in range(len(ids)):
            out.append(
                RetrievedCase(
                    id=ids[i],
                    document=docs[i],
                    metadata=metas[i] or {},
                    distance=float(dists[i]),
                )
            )
        return out

    def stats(self) -> dict:
        return {"count": self.collection.count(), "collection": self.collection.name}

    def reset(self) -> None:
        """Drop and recreate this collection (empty). Used by the eval harness
        to guarantee a leakage-free corpus on every run."""
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass  # collection may not exist yet
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name, metadata={"hnsw:space": "cosine"}
        )
