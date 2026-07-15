import hmac
from dataclasses import dataclass
from functools import lru_cache

from fastapi import Header, HTTPException

from app.config import Settings, get_settings
from app.llm import LLMClient
from rag.embeddings import Embedder
from rag.store import CorpusStore


@dataclass
class Deps:
    settings: Settings
    llm: LLMClient
    store: CorpusStore


def build_deps(settings: Settings) -> Deps:
    embedder = Embedder(settings.ollama_base_url, settings.embed_model)
    store = CorpusStore(settings.chroma_dir, settings.collection_name, embedder)
    llm = LLMClient(
        settings.ollama_base_url, settings.llm_model,
        temperature=settings.llm_temperature, max_retries=settings.llm_max_retries,
    )
    return Deps(settings=settings, llm=llm, store=store)


@lru_cache
def get_deps() -> Deps:
    return build_deps(get_settings())


def require_api_key(
    x_api_key: str | None = Header(default=None),
    settings: Settings = None,
) -> None:
    settings = settings or get_settings()
    if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
