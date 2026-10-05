import hmac
import os
import tempfile

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, UploadFile

from app.deps import Deps, get_deps
from app.pipeline import adjudicate
from app.pipeline_fastv2 import adjudicate_fastv2
from app.pipeline_fastv3 import adjudicate_fastv3
from app.pipeline_fastv4 import adjudicate_fastv4
from app.pipeline_fastv4_1 import adjudicate_fastv4_1
from app.pipeline_fastv4_2 import adjudicate_fastv4_2
from app.pipeline_fastv4_3 import adjudicate_fastv4_3
from app.pipeline_fastv4_4 import adjudicate_fastv4_4
from app.pipeline_fastv4_5 import adjudicate_fastv4_5
from app.pipeline_merged import adjudicate_merged
from app.pipeline_model_test import MODEL_TESTS, adjudicate_model_test
from app.pipeline_model_test_fast import FAST_TESTS, adjudicate_fast_model_test
from app.pipeline_model_test_pattern import PATTERN_TESTS, adjudicate_pattern_model_test
from ingest.ingest import load_rows, _parse_id
from models.adjudication import (
    AdjudicationResult, CaseInput, FastAdjudicationResult, FastV2AdjudicationResult,
    FastV3AdjudicationResult, FastV4AdjudicationResult, FastV41AdjudicationResult, FastV42AdjudicationResult,
    FastV43AdjudicationResult, FastV44AdjudicationResult, FastV45AdjudicationResult, MatchQuality,
    ModelTestAdjudicationResult,
    PrecedentRef,
)

app = FastAPI(
    title="BLNS Alert Adjudication (advisory)",
    version="0.2.0",
    description="Local, offline advisory adjudication of LexisNexis watchlist alerts. "
                "LAN-only. Recommendations are advisory; a human makes the final call.",
)

MAX_BATCH = 500


def _adjudicate_one(case, deps):
    try:
        return adjudicate(case, llm=deps.llm, store=deps.store, settings=deps.settings)
    except Exception as e:
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"],
        )


def _adjudicate_fast_one(case, deps):
    try:
        return adjudicate_merged(case, llm=deps.llm, store=deps.store, settings=deps.settings)
    except Exception as e:
        # FastAdjudicationResult (not AdjudicationResult) so every /adjudicate/fast
        # item carries a comparison_trace key, error stubs included.
        return FastAdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"],
        )


def _adjudicate_fastv2_one(case, deps):
    try:
        return adjudicate_fastv2(case, llm=deps.llm, store=deps.store, history=deps.history,
                                 settings=deps.settings)
    except Exception as e:
        return FastV2AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv3_one(case, deps):
    try:
        return adjudicate_fastv3(case, llm=deps.llm, store=deps.store, history=deps.history,
                                 settings=deps.settings)
    except Exception as e:
        return FastV3AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv4_one(case, deps):
    try:
        return adjudicate_fastv4(case, llm=deps.llm, store=deps.store, history=deps.history,
                                 settings=deps.settings)
    except Exception as e:
        return FastV4AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv4_1_one(case, deps):
    try:
        return adjudicate_fastv4_1(case, llm=deps.llm, store=deps.store, history=deps.history,
                                   settings=deps.settings)
    except Exception as e:
        return FastV41AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv4_2_one(case, deps):
    try:
        return adjudicate_fastv4_2(case, llm=deps.llm, store=deps.store, history=deps.history,
                                   settings=deps.settings)
    except Exception as e:
        return FastV42AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv4_3_one(case, deps):
    try:
        return adjudicate_fastv4_3(case, llm=deps.llm, store=deps.store, history=deps.history,
                                   settings=deps.settings)
    except Exception as e:
        return FastV43AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv4_4_one(case, deps):
    try:
        return adjudicate_fastv4_4(case, llm=deps.llm, store=deps.store, history=deps.history,
                                   settings=deps.settings)
    except Exception as e:
        return FastV44AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
        )


def _adjudicate_fastv4_5_one(case, deps):
    try:
        return adjudicate_fastv4_5(case, llm=deps.llm, store=deps.store, history=deps.history,
                                   settings=deps.settings)
    except Exception as e:
        return FastV45AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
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


# --- Swagger request-body examples (docs only; both single and batch are accepted) ---
_CASE_EX = {
    "id": "case-1",
    "search_fields": "Beneficiary Name, Country",
    "search_fields_value": "Globex Imports SA | Costa Rica",
    "xml_entity_name": "Globex Imports, S.A.",
    "xml_best_name": "Globex Imports, S.A.",
    "xml_full_name": "Globex Imports, S.A.",
    "xml_score": 98,
    "xml_listing": "Entity Type: Company. Reason: Adverse Media - alleged tax evasion. Country: Costa Rica.",
}
_CASE_EX_2 = {
    "id": "case-2",
    "search_fields": "Beneficiary Name",
    "search_fields_value": "John Smith | US",
    "xml_entity_name": "SMITH, JOHN",
    "xml_score": 95,
    "xml_listing": "Entity Type: Individual. Reason: Terrorism Financing.",
}
ADJUDICATE_EXAMPLES = {
    "single": {"summary": "Single case (one object)", "value": _CASE_EX},
    "batch": {"summary": "Batch (list of cases)", "value": [_CASE_EX, _CASE_EX_2]},
}
@app.post("/adjudicate")
def adjudicate_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                        x_api_key: str | None = Header(default=None),
                        deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_one(c, deps) for c in body]
    return adjudicate(body, llm=deps.llm, store=deps.store, settings=deps.settings)


@app.post("/adjudicate/fast")
def adjudicate_fast_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                            x_api_key: str | None = Header(default=None),
                            deps: Deps = Depends(get_deps)):
    """Faster 2-call variant of /adjudicate (merged reasoning passes). Same request/
    response shape as /adjudicate; accepts a single case or a list (batch)."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fast_one(c, deps) for c in body]
    return adjudicate_merged(body, llm=deps.llm, store=deps.store, settings=deps.settings)


@app.post("/adjudicate/fastv2")
def adjudicate_fastv2_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                               x_api_key: str | None = Header(default=None),
                               deps: Deps = Depends(get_deps)):
    """/adjudicate/fast with a deterministic gate: a case whose Python score is below
    0.80 is answered without the LLM (CLEAR, or REVIEW when the same entity was
    previously confirmed), with a written reason. History from SQLite. Same request
    shape as /adjudicate/fast; the response adds llm_called and gate."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv2_one(c, deps) for c in body]
    return adjudicate_fastv2(body, llm=deps.llm, store=deps.store, history=deps.history,
                             settings=deps.settings)


@app.post("/adjudicate/fastv3")
def adjudicate_fastv3_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                               x_api_key: str | None = Header(default=None),
                               deps: Deps = Depends(get_deps)):
    """Python decides the facts and the risk (config/risk_sources.json); one short LLM
    call judges identity and precedent; Python applies the policy. Exact repeats of a
    past alert and cases scoring below 0.80 are answered without the LLM. Same request
    shape as /adjudicate/fast; the response adds llm_called, gate, risk_rating,
    risk_sources and rule_applied."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv3_one(c, deps) for c in body]
    return adjudicate_fastv3(body, llm=deps.llm, store=deps.store, history=deps.history,
                             settings=deps.settings)


@app.post("/adjudicate/fastv4")
def adjudicate_fastv4_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                               x_api_key: str | None = Header(default=None),
                               deps: Deps = Depends(get_deps)):
    """The team's own past decisions first: past alerts on the same LexisNexis listing
    or for the same customer are shown to one short LLM call, which says which one
    fits and whether the analyst's reason still holds; Python applies the precedent
    policy and returns the evidence. Alerts with no reusable precedent follow
    /adjudicate/fastv3. Adds precedent_evidence and precedents_considered."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv4_one(c, deps) for c in body]
    return adjudicate_fastv4(body, llm=deps.llm, store=deps.store, history=deps.history,
                             settings=deps.settings)


@app.post("/adjudicate/fastv4.1")
def adjudicate_fastv4_1_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                                 x_api_key: str | None = Header(default=None),
                                 deps: Deps = Depends(get_deps)):
    """fastv4 with the team's reasoning reused: direct precedents (same listing / same
    customer) or, without them, similar past decisions on other customers; Python
    checks each analyst reason on the new alert; the AI looks for positive evidence
    the alert is OUR customer. Adds basis and evidence_ours."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv4_1_one(c, deps) for c in body]
    return adjudicate_fastv4_1(body, llm=deps.llm, store=deps.store, history=deps.history,
                               settings=deps.settings)


@app.post("/adjudicate/fastv4.2")
def adjudicate_fastv4_2_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                                 x_api_key: str | None = Header(default=None),
                                 deps: Deps = Depends(get_deps)):
    """fastv4.1 with the policy built around the goal: a customer with any confirmed
    past match is never auto-cleared; a past clearance of this customer or listing is
    followed unless Python finds the reason no longer holds or real evidence it is our
    customer; a similar case on another customer clears only Low-rated listings."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv4_2_one(c, deps) for c in body]
    return adjudicate_fastv4_2(body, llm=deps.llm, store=deps.store, history=deps.history,
                               settings=deps.settings)


@app.post("/adjudicate/fastv4.3")
def adjudicate_fastv4_3_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                                 x_api_key: str | None = Header(default=None),
                                 deps: Deps = Depends(get_deps)):
    """Should we clear this hit, judged from how similar hits were whitelisted before:
    exact repeat of a whitelisted alert -> CLEAR; score < 0.80 -> CLEAR; otherwise the
    similar past whitelisted alerts (screened name and listed name both >= 0.80) go to
    one AI call -> CLEAR / FLAG (similar but not sure) / REVIEW (nothing comparable)."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv4_3_one(c, deps) for c in body]
    return adjudicate_fastv4_3(body, llm=deps.llm, store=deps.store, history=deps.history,
                               settings=deps.settings)


@app.post("/adjudicate/fastv4.4")
def adjudicate_fastv4_4_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                                 x_api_key: str | None = Header(default=None),
                                 deps: Deps = Depends(get_deps)):
    """fastv4.3 with step 5 widened: a past whitelisted alert is similar when the screened
    name OR the matched listed name is similar (>= 0.80); up to 10 are shown to the AI."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv4_4_one(c, deps) for c in body]
    return adjudicate_fastv4_4(body, llm=deps.llm, store=deps.store, history=deps.history,
                               settings=deps.settings)


@app.post("/adjudicate/fastv4.5")
def adjudicate_fastv4_5_endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                                 x_api_key: str | None = Header(default=None),
                                 deps: Deps = Depends(get_deps)):
    """fastv4.4 with step 5 on the LexisNexis side only: past whitelisted alerts with a
    similar listed name (>= 0.80) or found by the meaning search; our customer's name is
    not used to find cases. Up to 20 cases go to the AI."""
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        if len(body) > MAX_BATCH:
            raise HTTPException(status_code=413,
                                detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                       "split into smaller requests")
        return [_adjudicate_fastv4_5_one(c, deps) for c in body]
    return adjudicate_fastv4_5(body, llm=deps.llm, store=deps.store, history=deps.history,
                               settings=deps.settings)



# ---- model tests: one endpoint per model, /adjudicate/modeltest/<model> --------------------
def _model_test_one(key, case, deps):
    run = (adjudicate_fast_model_test if key in FAST_TESTS else
           adjudicate_pattern_model_test if key in PATTERN_TESTS else adjudicate_model_test)
    try:
        return run(key, case, llm=deps.llm, store=deps.store, history=deps.history, settings=deps.settings)
    except Exception as e:
        return ModelTestAdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"], llm_called=False, gate="error",
            model_test=dict(key=key, label=_TESTS[key]["label"], model=_TESTS[key]["model"],
                            error=f"{type(e).__name__}"))


_TESTS = {**MODEL_TESTS, **FAST_TESTS, **PATTERN_TESTS}


def _model_test_endpoint(key):
    spec = _TESTS[key]

    def endpoint(body: CaseInput | list[CaseInput] = Body(openapi_examples=ADJUDICATE_EXAMPLES),
                 x_api_key: str | None = Header(default=None), deps: Deps = Depends(get_deps)):
        _check_api_key(x_api_key, deps)
        if isinstance(body, list):
            if len(body) > MAX_BATCH:
                raise HTTPException(status_code=413,
                                    detail=f"batch too large: {len(body)} cases > MAX_BATCH ({MAX_BATCH}); "
                                           "split into smaller requests")
            return [_model_test_one(key, c, deps) for c in body]
        return _model_test_one(key, body, deps)

    endpoint.__name__ = f"model_test_{key.replace('-', '_')}_endpoint"
    endpoint.__doc__ = (
        f"MODEL TEST - {spec['label']} ({spec['model']}): fastv4.4 with up to 5 similar whitelisted cases, "
        "the compact prompt and a 4,096-token window, aiming at about 5 s per AI call."
        if key in FAST_TESTS else
        f"MODEL TEST - {spec['label']} ({spec['model']}): exact repeat / score < 0.80 -> CLEAR; otherwise every past "
        "whitelisting of the same listed entity and the analysts' notes go to the AI, which decides whether the hit "
        "fits the whitelisted pattern (CLEAR) or needs review (REVIEW). No field-by-field checks."
        if key in PATTERN_TESTS else
        f"MODEL TEST - {spec['label']} ({spec['model']}): fastv4.4 with up to 10 similar whitelisted cases, the "
        "AI call made by this model with thinking on (12,288-token window).") + (
        " Adds model_test: the AI's own decision before Python's checks, timings and the model's thinking.")
    return endpoint


for _key in _TESTS:
    app.post(f"/adjudicate/modeltest/{_key}", summary=f"MODEL TEST - {_TESTS[_key]['label']}")(
        _model_test_endpoint(_key))

def _to_float(v):
    try:
        return float(v) if v is not None and str(v).strip() != "" else None
    except (TypeError, ValueError):
        return None


def row_to_caseinput(row: dict) -> CaseInput:
    rid = _parse_id(row.get("ID"))
    return CaseInput(
        id=rid,
        search_fields=row.get("SEARCH_FIELDS"),
        search_fields_value=row.get("SEARCH_FIELDS_VALUE"),
        xml_entity_name=row.get("XML_ENTITY_NAME"),
        xml_best_name=row.get("XML_BEST_NAME"),
        xml_full_name=row.get("XML_FULL_NAME"),
        xml_entity_score=_to_float(row.get("XML_ENTITY_SCORE")),
        xml_score=_to_float(row.get("XML_SCORE")),
        xml_listing=row.get("XML_LISTING"),
    )


@app.post("/adjudicate/batch", response_model=list[AdjudicationResult])
def adjudicate_batch(file: UploadFile,
                     max_rows: int = Query(50, ge=1, le=500),
                     x_api_key: str | None = Header(default=None),
                     deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
    try:
        try:
            tmp.write(file.file.read())
        finally:
            tmp.close()
        rows = load_rows(tmp.name)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    results: list[AdjudicationResult] = []
    for row in rows:
        if _parse_id(row.get("ID")) is None:
            continue
        if len(results) >= max_rows:
            break
        case = row_to_caseinput(row)
        try:
            results.append(
                adjudicate(case, llm=deps.llm, store=deps.store, settings=deps.settings)
            )
        except Exception as e:
            results.append(AdjudicationResult(
                id=case.id, disposition="REVIEW", confidence=0.0,
                match_quality=MatchQuality(level="Low", is_match=False,
                                           rationale="adjudication error"),
                rationale=f"Adjudication failed for this row ({type(e).__name__}); "
                          "routed to human review.",
                trace=["error: adjudication raised"],
            ))
    return results
