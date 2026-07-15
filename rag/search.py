import argparse
import sys

from app.config import get_settings
from rag.embeddings import Embedder
from rag.store import CorpusStore


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description="Search the historical corpus.")
    parser.add_argument("query", help="free-text query")
    parser.add_argument("-k", type=int, default=None, help="top-k (default from settings)")
    args = parser.parse_args()

    settings = get_settings()
    embedder = Embedder(settings.ollama_base_url, settings.embed_model)
    store = CorpusStore(settings.chroma_dir, settings.collection_name, embedder)
    k = args.k or settings.top_k

    results = store.query(args.query, k=k)
    print(f"Corpus size: {store.stats()['count']}. Top {len(results)} for query:\n")
    for r in results:
        snippet = (r.document[:160] + "...") if len(r.document) > 160 else r.document
        print(f"  id={r.id}  verdict={r.metadata.get('verdict')}  dist={r.distance:.4f}")
        print(f"    {snippet}\n")


if __name__ == "__main__":
    main()
