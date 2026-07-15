import hmac

from fastapi import Depends, FastAPI, Header, HTTPException, Query

from app.deps import Deps, get_deps
from app.pipeline import adjudicate
from models.adjudication import AdjudicationResult, CaseInput, PrecedentRef

app = FastAPI(
    title="BLNS Alert Adjudication (advisory)",
    version="0.2.0",
    description="Local, offline advisory adjudication of LexisNexis watchlist alerts. "
                "LAN-only. Recommendations are advisory; a human makes the final call.",
)


def _check_api_key(x_api_key: str | None, deps: Deps) -> None:
    if deps.settings.api_key and not hmac.compare_digest(x_api_key or "", deps.settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.get("/health")
def health(x_api_key: str | None = Header(default=None), deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    return {"status": "ok", "corpus_count": deps.store.stats()["count"]}


@app.get("/corpus/stats")
def corpus_stats(x_api_key: str | None = Header(default=None), deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    return deps.store.stats()


@app.get("/search", response_model=list[PrecedentRef])
def search(q: str = Query(..., description="free-text query"),
           k: int = Query(5, ge=1, le=50),
           x_api_key: str | None = Header(default=None),
           deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    retrieved = deps.store.query(q, k)
    return [
        PrecedentRef(id=r.id, verdict=r.metadata.get("verdict", "unknown"),
                     distance=r.distance, snippet=r.document[:200])
        for r in retrieved
    ]


@app.post("/adjudicate", response_model=AdjudicationResult)
def adjudicate_endpoint(case: CaseInput,
                        x_api_key: str | None = Header(default=None),
                        deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    return adjudicate(case, llm=deps.llm, store=deps.store, settings=deps.settings)
