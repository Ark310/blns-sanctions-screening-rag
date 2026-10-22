import hmac
import threading

from fastapi import BackgroundTasks, Body, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import ai_review, gateway2, groq_ai, wl_db
from app.deps import Deps, get_deps
from app.matching import match_alert
from models.adjudication import PrecedentRef
from models.wl_records import AddResult, MatchRequest, MatchResult, WLRecord

app = FastAPI(
    title="BLNS Alert Adjudication (advisory)",
    version="0.3.0",
    description="Local adjudication of LexisNexis watchlist alerts against each client's own whitelist. "
                "LAN-only. Recommendations are advisory; a human makes the final call.",
)

MAX_BATCH = 500             # alerts per /match request
MAX_ADD = 50_000            # records per /whitelist/add request
BIG_ADD = 200               # larger additions are embedded on the GPU in the background


def _check_api_key(x_api_key: str | None, deps: Deps) -> None:
    if deps.settings.api_key and not hmac.compare_digest(x_api_key or "", deps.settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def require_api_key(x_api_key: str | None = Header(default=None), deps: Deps = Depends(get_deps)) -> None:
    """Route dependency: runs before the body is validated, so a request without the key gets 401
    rather than a validation error."""
    _check_api_key(x_api_key, deps)


_KEYED = [Depends(require_api_key)]


def _error(status: int, code: str, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error_code": code, "message": message, **extra})


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    """A missing or blank ClientID gets its own error code; anything else is INVALID_REQUEST."""
    missing = []
    for e in exc.errors():
        loc = [p for p in e.get("loc", ()) if p != "body"]
        if loc and loc[-1] == "ClientID":
            at = next((p for p in loc if isinstance(p, int)), None)
            missing.append("the request" if at is None else f"record {at}")
    if missing:
        where = sorted(set(missing), key=str)
        return _error(400, "MISSING_CLIENT_ID",
                      "ClientID is required: whitelist records are only matched within the same client. "
                      f"Missing or blank in {', '.join(where[:20])}{' ...' if len(where) > 20 else ''}.")
    errors = [{"where": ".".join(str(p) for p in e.get("loc", ()) if p != "body"), "problem": e.get("msg")}
              for e in exc.errors() if e.get("type") != "list_type" and "list[" not in str(e.get("loc", ""))]
    return _error(422, "INVALID_REQUEST", "The request does not match the expected format.", errors=errors[:50])


# --------------------------------------------------------------- unchanged ---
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


# --------------------------------------------------------------- whitelist ---
_LISTING = ("Entity   Name: ACME TRADING LIMITED   Reference No.:10001   Reason: SDGT   Notes:Program: SDGT   "
            "Address Information    ---------------------------------------    Address Type: Unknown   "
            "City: Tehran   Country: Iran")
_RECORD = {
    "ClientID": "1", "Unique_ID": "1",
    "Screened_Fields": "Beneficiary Name,Beneficiary Country,Beneficiary City,Beneficiary Province",
    "Screened_Values": "ACME TRADING LTD,Canada,Toronto,Ontario",
    "Database_Screened": "OFAC SDN.BDF", "Screened_Date": "6/12/2014 2:00:00 PM",
    "Matched_Details": _LISTING,
    "Analyst_Allow_Reasoning": "False match - customer is a Canadian company in Toronto; listed entity is in Iran.",
}
ADD_EXAMPLES = {
    "single": {"summary": "One record", "value": _RECORD},
    "batch": {"summary": "Several records (e.g. an Excel sheet as JSON)",
              "value": [_RECORD, _RECORD | {"Unique_ID": "2", "Screened_Values": "ACME TRADING LTD,Canada,Ottawa,Ontario"}]},
}
_ALERT = {k: v for k, v in _RECORD.items() if k != "Analyst_Allow_Reasoning"} | {"Unique_ID": "9001"}
MATCH_EXAMPLES = {
    "single": {"summary": "One alert", "value": _ALERT},
    "batch": {"summary": "Several alerts", "value": [_ALERT, _ALERT | {"Unique_ID": "9002"}]},
}


_EMBED_LOCK = threading.Lock()


def _embed_in_background(client_ids: list[str], on_gpu: bool):
    """Build the embedding cache for new records now, so the first /match does not wait for it.
    One run at a time: a later run finds the earlier one's work done and embeds only the rest."""
    cfg = gateway2.Gateway2Config(embed_on_cpu=not on_gpu, embed_timeout_s=300)
    with _EMBED_LOCK:
        con = wl_db.connect()
        try:
            for c in client_ids:
                gateway2.embed_missing(con, gateway2.ollama_embedder(cfg), cfg, c)
        finally:
            con.close()


@app.post("/whitelist/add", response_model=AddResult, tags=["whitelist"], dependencies=_KEYED)
def whitelist_add(background: BackgroundTasks,
                  body: WLRecord | list[WLRecord] = Body(openapi_examples=ADD_EXAMPLES),
                  deps: Deps = Depends(get_deps)):
    """Add whitelisted records - one, or a list (an Excel sheet converted to JSON). A record is
    identified by ClientID + Unique_ID; sending the same pair again replaces the stored record.
    All records of a request are saved, or none."""
    records = body if isinstance(body, list) else [body]
    if len(records) > MAX_ADD:
        return _error(413, "BATCH_TOO_LARGE", f"{len(records)} records; send at most {MAX_ADD} per request.")
    con = wl_db.connect()
    try:
        with con:
            out = [dict(ClientID=r.ClientID.strip(), Unique_ID=r.Unique_ID.strip(),
                        status=wl_db.upsert(con, r.model_dump())) for r in records]
    finally:
        con.close()
    background.add_task(_embed_in_background, sorted({r["ClientID"] for r in out}), len(records) > BIG_ADD)
    return AddResult(added=sum(r["status"] == "added" for r in out),
                     replaced=sum(r["status"] == "replaced" for r in out), records=out)


@app.get("/whitelist/{client_id}/{unique_id}", tags=["whitelist"], dependencies=_KEYED)
def whitelist_get(client_id: str, unique_id: str):
    """One stored whitelist record."""
    con = wl_db.connect()
    try:
        rec = wl_db.get_record(con, client_id, unique_id)
    finally:
        con.close()
    if rec is None:
        return _error(404, "NOT_FOUND", f"No whitelist record {unique_id} for client {client_id}.")
    return rec


# ------------------------------------------------------------------- match ---
def _run_match(body, chat, model: str):
    alerts = body if isinstance(body, list) else [body]
    if len(alerts) > MAX_BATCH:
        return _error(413, "BATCH_TOO_LARGE", f"{len(alerts)} alerts; send at most {MAX_BATCH} per request.")
    done = []
    con = wl_db.connect()
    try:
        for a in alerts:
            done.append(match_alert(a.model_dump(), con, chat=chat, model=model))
    except groq_ai.GroqLimitReached as e:
        return _error(429, "GROQ_LIMIT_REACHED", "Groq limit reached", detail=str(e),
                      completed=[r.model_dump(exclude={"comparison_trace"}) for r in done],
                      not_run=[a.Unique_ID for a in alerts[len(done):]])
    finally:
        con.close()
    return done


@app.post("/match/local", response_model=list[MatchResult], tags=["match"], dependencies=_KEYED)
def match_local(body: MatchRequest | list[MatchRequest] = Body(openapi_examples=MATCH_EXAMPLES),
                deps: Deps = Depends(get_deps)):
    """Check alerts against the client's whitelist; the AI review runs on this server
    (gpt-oss 20B). Only whitelist records with the same ClientID are used."""
    cfg = ai_review.AIReviewConfig(ollama_url=deps.settings.ollama_base_url)
    return _run_match(body, ai_review.ollama_chat(cfg), f"local {cfg.model}")


@app.post("/match/groq", response_model=list[MatchResult], tags=["match"], dependencies=_KEYED)
def match_groq(body: MatchRequest | list[MatchRequest] = Body(openapi_examples=MATCH_EXAMPLES),
               deps: Deps = Depends(get_deps)):
    """Check alerts against the client's whitelist; the AI review runs on Groq Cloud
    (qwen3.8-27b). Only whitelist records with the same ClientID are used. No fallback: when
    Groq's limit is reached the request fails with GROQ_LIMIT_REACHED."""
    try:
        chat = groq_ai.groq_chat(settings=deps.settings)
    except groq_ai.GroqNotConfigured as e:
        return _error(503, "GROQ_NOT_CONFIGURED", str(e))
    return _run_match(body, chat, f"groq {groq_ai.GroqConfig().model}")
