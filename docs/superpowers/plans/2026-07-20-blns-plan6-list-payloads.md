# BLNS Local LLM — Plan 6: List (batch) payloads for /adjudicate and /adjudicate/hybrid

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let both adjudication endpoints accept a JSON **list** of cases in one request (not just a single object), returning a list of results — so many cases can be submitted at once. Backward-compatible: a single object still works and returns a single result.

**Architecture:** `POST /adjudicate` accepts `CaseInput | list[CaseInput]`. `POST /adjudicate/hybrid` accepts `HybridAdjudicateRequest` (single `{case, prompts}`) **or** a new `HybridBatchRequest` (`{prompts, cases:[...]}` — one shared prompts applied to every case). List paths process items with **per-item error isolation** (a failing case yields a REVIEW "error" result instead of 500-ing the whole batch), capped at `MAX_BATCH`.

**Tech Stack:** Unchanged. Builds on `plan5-prompt-config` (has both endpoints + prompt config).

## Global Constraints

- **Backward-compatible.** A single `CaseInput` to `/adjudicate` and a single `{case, prompts}` to `/adjudicate/hybrid` behave exactly as today (single result; single path unchanged, still 500s on an unhandled error). Only the new list forms add behavior.
- **Shared prompts for hybrid batch.** `HybridBatchRequest = {prompts: PromptOverrides (default), cases: list[CaseInput]}` — the one `prompts` block applies to every case. Prompt-config precedence (request > config file > code default) is unchanged and applies to the shared `prompts`.
- **Per-item error isolation on list paths only.** A case whose adjudication raises becomes a fallback `AdjudicationResult` (disposition REVIEW, confidence 0.0, error note) — the batch never 500s as a whole. The single-object paths keep their current behavior (may 500).
- **Cap:** `MAX_BATCH = 500` items per request; extra items beyond the cap are not processed (documented).
- **No new logging / no PII in logs.** Advisory, offline, LAN-only — unchanged.
- **All unit tests offline** via injected fakes.
- **Runtime note (doc only):** a large list is processed synchronously in one HTTP request and can take minutes on the 8 GB GPU; clients should use a generous read timeout, or split very large sets.

## File Structure

```
models/adjudication.py   # MODIFY: add HybridBatchRequest
app/api.py               # MODIFY: /adjudicate and /adjudicate/hybrid accept single|list; helpers + cap
tests/test_api.py            # MODIFY: list form + per-item isolation + single still works
tests/test_api_hybrid.py     # MODIFY: batch {prompts,cases} form + single still works
```

Reused (verified): `adjudicate` (app.pipeline), `adjudicate_hybrid` (app.pipeline_hybrid), `CaseInput`, `PromptOverrides`, `HybridAdjudicateRequest`, `AdjudicationResult`, `MatchQuality` (models.adjudication), `_check_api_key`, `get_deps`, `Deps` (app.api). Current single endpoints: `POST /adjudicate` body `CaseInput` -> `AdjudicationResult`; `POST /adjudicate/hybrid` body `HybridAdjudicateRequest` -> `AdjudicationResult`.

---

### Task 1: List/batch support on both endpoints

**Files:**
- Modify: `models/adjudication.py`
- Modify: `app/api.py`
- Test: `tests/test_api.py`, `tests/test_api_hybrid.py`

**Interfaces:**
- Produces:
  - `models.adjudication.HybridBatchRequest(BaseModel)`: `prompts: PromptOverrides = Field(default_factory=PromptOverrides)`, `cases: list[CaseInput]`.
  - `app/api.py` constant `MAX_BATCH = 500`; helpers `_adjudicate_one(case, deps) -> AdjudicationResult` and `_adjudicate_hybrid_one(case, prompts, deps) -> AdjudicationResult` (each wraps its pipeline call in try/except → fallback REVIEW result on error).
  - `POST /adjudicate` now accepts `CaseInput | list[CaseInput]`; single -> single result (unchanged, not error-isolated), list -> `list[AdjudicationResult]` (error-isolated, capped).
  - `POST /adjudicate/hybrid` now accepts `HybridAdjudicateRequest | HybridBatchRequest`; single `{case,prompts}` -> single result (unchanged), `{prompts,cases}` -> `list[AdjudicationResult]` (error-isolated, capped, shared prompts).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_api.py` (reuses the existing `FakeDeps`, `FakeStore`, `get_deps` override pattern already in that file):

```python
def test_adjudicate_accepts_list(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    r = client.post("/adjudicate", json=[{"id": "a"}, {"id": "b"}])
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and [x["id"] for x in body] == ["a", "b"]


def test_adjudicate_single_still_returns_single(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    r = client.post("/adjudicate", json={"id": "solo"})
    assert r.status_code == 200
    assert isinstance(r.json(), dict) and r.json()["id"] == "solo"


def test_adjudicate_list_isolates_per_item_errors(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    def flaky(case, *, llm, store, settings):
        if case.id == "bad":
            raise RuntimeError("boom")
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, rationale="ok", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate", flaky)
    client = TestClient(app)
    r = client.post("/adjudicate", json=[{"id": "ok1"}, {"id": "bad"}, {"id": "ok2"}])
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 3
    bad = next(x for x in body if x["id"] == "bad")
    assert bad["disposition"] == "REVIEW" and bad["confidence"] == 0.0
```

Append to `tests/test_api_hybrid.py`:

```python
def test_hybrid_accepts_batch_with_shared_prompts(monkeypatch):
    from dataclasses import dataclass
    @dataclass
    class FakeDeps2:
        settings: object
        llm: object
        store: object
    deps = FakeDeps2(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    seen = []
    import app.api as api_mod
    def fake(case, prompts, *, llm, store, settings):
        seen.append((case.id, prompts.match_quality))
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, rationale="c", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate_hybrid", fake)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid",
                    json={"prompts": {"match_quality": "SHARED RULE"},
                          "cases": [{"id": "h1"}, {"id": "h2"}]})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and [x["id"] for x in body] == ["h1", "h2"]
    assert seen == [("h1", "SHARED RULE"), ("h2", "SHARED RULE")]   # shared prompts applied to each
    app.dependency_overrides.clear()


def test_hybrid_single_still_works(monkeypatch):
    from dataclasses import dataclass
    @dataclass
    class FakeDeps2:
        settings: object
        llm: object
        store: object
    deps = FakeDeps2(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate_hybrid",
                        lambda case, prompts, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid", json={"case": {"id": "solo"}, "prompts": {}})
    assert r.status_code == 200
    assert isinstance(r.json(), dict) and r.json()["id"] == "solo"
    app.dependency_overrides.clear()
```

(Check the top of each test file for the imports used — `MatchQuality`, `AdjudicationResult`, `Settings`, `TestClient`, `app`, `get_deps`. `test_api.py` already imports `MatchQuality`/`AdjudicationResult`/`Settings`; add any missing import.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api.py tests/test_api_hybrid.py -v`
Expected: FAIL — list bodies rejected (422) / `HybridBatchRequest` missing.

- [ ] **Step 3: Add `HybridBatchRequest` to `models/adjudication.py`**

After `HybridAdjudicateRequest`:

```python
class HybridBatchRequest(BaseModel):
    prompts: PromptOverrides = Field(default_factory=PromptOverrides)
    cases: list[CaseInput]
```

- [ ] **Step 4: Update `app/api.py`**

Add to the imports from `models.adjudication` (extend the existing import line): `HybridBatchRequest`.

Add near the top (after `app = FastAPI(...)` / other module constants):

```python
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


def _adjudicate_hybrid_one(case, prompts, deps):
    try:
        return adjudicate_hybrid(case, prompts, llm=deps.llm, store=deps.store, settings=deps.settings)
    except Exception as e:
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=0.0,
            match_quality=MatchQuality(level="Low", is_match=False, rationale="adjudication error"),
            rationale=f"Adjudication failed for this case ({type(e).__name__}); routed to human review.",
            trace=["error: adjudication raised"],
        )
```

(Ensure `MatchQuality` is imported from `models.adjudication` in `app/api.py`; add it to the import if missing.)

Replace the existing `/adjudicate` endpoint with (note: drop `response_model` since the return is single-or-list; single path stays exactly as before — a direct `adjudicate(...)` call, not error-isolated):

```python
@app.post("/adjudicate")
def adjudicate_endpoint(body: CaseInput | list[CaseInput],
                        x_api_key: str | None = Header(default=None),
                        deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    if isinstance(body, list):
        return [_adjudicate_one(c, deps) for c in body[:MAX_BATCH]]
    return adjudicate(body, llm=deps.llm, store=deps.store, settings=deps.settings)
```

Replace the existing `/adjudicate/hybrid` endpoint with:

```python
@app.post("/adjudicate/hybrid")
def adjudicate_hybrid_endpoint(body: HybridAdjudicateRequest | HybridBatchRequest,
                               x_api_key: str | None = Header(default=None),
                               deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    if isinstance(body, HybridBatchRequest):
        return [_adjudicate_hybrid_one(c, body.prompts, deps) for c in body.cases[:MAX_BATCH]]
    return adjudicate_hybrid(body.case, body.prompts, llm=deps.llm, store=deps.store, settings=deps.settings)
```

Leave `/adjudicate/batch`, `/health`, `/corpus/stats`, `/search` unchanged.

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api.py tests/test_api_hybrid.py -v`
Expected: PASS (new list/batch tests + all existing single-object tests).

- [ ] **Step 6: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS (no regressions).

- [ ] **Step 7: Commit**

```bash
git add models/adjudication.py app/api.py tests/test_api.py tests/test_api_hybrid.py
git commit -m "feat: /adjudicate and /adjudicate/hybrid accept single or list (batch) payloads"
```

---

### Task 2: Operational verification + tag

**Files:** none (operational)

- [ ] **Step 1: Start the API** (background): `powershell -ExecutionPolicy Bypass -File scripts/run_api.ps1`; confirm `/health` = 200.

- [ ] **Step 2: Verify /adjudicate list form** — POST a 2-case list, confirm a JSON **array** of 2 results:
```bash
curl -s -X POST http://127.0.0.1:8000/adjudicate -H "Content-Type: application/json" -d '[
  {"id":"L1","search_fields_value":"ACME LTD | UK","xml_entity_name":"Acme Ltd","xml_score":90,"xml_listing":"Entity Type: Company. Reason: Adverse Media - fraud. Country: UK."},
  {"id":"L2","search_fields_value":"John Smith | US","xml_entity_name":"SMITH, JOHN","xml_score":95,"xml_listing":"Entity Type: Individual. Reason: Terrorism Financing."}
]' | python -c "import sys,json;d=json.load(sys.stdin);print('list len',len(d));[print(x['id'],x['disposition']) for x in d]"
```
Expected: `list len 2` + a disposition per id. Also confirm single still works: POST one object `{...}` → a single object response.

- [ ] **Step 3: Verify /adjudicate/hybrid batch form** — POST `{prompts, cases:[...]}`, confirm array:
```bash
curl -s -X POST http://127.0.0.1:8000/adjudicate/hybrid -H "Content-Type: application/json" -d '{
  "prompts":{},
  "cases":[
    {"id":"H1","search_fields_value":"ACME LTD | UK","xml_entity_name":"Acme Ltd","xml_score":90,"xml_listing":"Entity Type: Company. Reason: Adverse Media - fraud. Country: UK."},
    {"id":"H2","search_fields_value":"John Smith | US","xml_entity_name":"SMITH, JOHN","xml_score":95,"xml_listing":"Entity Type: Individual. Reason: Terrorism Financing."}
  ]
}' | python -c "import sys,json;d=json.load(sys.stdin);print('list len',len(d));[print(x['id'],x['disposition'],(x['risk'] or {}).get('category')) for x in d]"
```
Expected: `list len 2` + results. Confirm single `{case,prompts}` still returns a single object.

- [ ] **Step 4: Stop the API and tag**
Stop the background API. Then:
```bash
git tag -a v0.6.0-list-payloads -m "Both adjudication endpoints accept single or list (batch) JSON payloads; hybrid batch shares one prompts block; per-item error isolation on list paths."
```

---

## Self-Review

**Design coverage:**
- Both endpoints accept single + list → Task 1 (`CaseInput | list[CaseInput]`, `HybridAdjudicateRequest | HybridBatchRequest`). ✓
- Backward-compatible single behavior → single path calls the pipeline directly (unchanged), tests assert single returns a single object. ✓
- Hybrid batch shares one prompts block → `HybridBatchRequest.prompts` applied to each case; test asserts the same prompts reached every case. ✓
- Per-item error isolation on list paths → `_adjudicate_one`/`_adjudicate_hybrid_one`; test asserts a raising case yields REVIEW/0.0 without failing the batch. ✓
- Cap → `MAX_BATCH` slice. ✓
- No new logging / offline tests → unchanged; fakes used. ✓

**Placeholder scan:** none. **Type consistency:** `HybridBatchRequest{prompts,cases}` used in schema + endpoint; `_adjudicate_one`/`_adjudicate_hybrid_one` return `AdjudicationResult`; endpoints return `AdjudicationResult` (single) or `list[AdjudicationResult]`; `adjudicate`/`adjudicate_hybrid` signatures unchanged. Union request bodies rely on pydantic v2 smart-union (object with `case` -> HybridAdjudicateRequest; object with `cases` -> HybridBatchRequest; JSON array -> list). ✓

**Known/accepted:** dropping `response_model` on the two endpoints means their OpenAPI response schema becomes generic (single-or-list) — acceptable; the models still validate on the way in. Large synchronous batches can be slow / risk client read-timeouts — documented; `MAX_BATCH` bounds it; callers can split. If pydantic mis-resolves an ambiguous `{case, cases}` payload, that's an invalid mixed body (documented — send one shape).
