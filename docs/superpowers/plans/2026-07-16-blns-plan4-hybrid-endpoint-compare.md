# BLNS Local LLM — Plan 4: Hybrid Endpoint (blocking checks + configurable prompts) + Comparison Tool

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second, opt-in adjudication path — `/adjudicate/hybrid` — that runs deterministic **blocking checks** before the LLM and lets the caller **fully configure the per-step prompt instructions from the request**, without touching the working `/adjudicate`. Plus a standalone `compare.py` that runs cases through both paths and produces an evidence-based verdict (divergences + scored against historical analyst verdicts + a "needs human review" list).

**Architecture:** The current pipeline/prompts/endpoint are frozen as the A baseline. A new B path adds a deterministic `blocking` module whose results are injected into the LLM prompts as grounded facts, and a hybrid prompt layer where each step's *instruction* text is caller-supplied (or falls back to a default) while the *data injection + JSON-schema contract* stay code-locked so a bad instruction can't break the pipeline. Comparison happens in a separate offline tool — the serving app never logs PII (company policy).

**Tech Stack:** Unchanged — Python 3.11, FastAPI, pydantic v2, Ollama (`qwen3:8b` + `bge-m3`), Chroma. Reuses all Plan 1–3 modules. Builds on the **plan3-decouple-risk** code (risk already decoupled).

## Global Constraints

- **Do not modify the A path.** `app/pipeline.py`, `app/prompts.py`, and the existing `POST /adjudicate` stay byte-unchanged. B is additive.
- **No in-app PII logging.** The serving app writes no request/response content to logs (company policy). All comparison happens in the standalone `compare.py`, whose data input/output files are gitignored and local-only. Only `compare.py`'s **code** is committed, never its data files.
- **Offline / LAN-only.** Only local Ollama (`http://127.0.0.1:11434`) + local Chroma. No outbound calls.
- **Prompt-configurability guardrail:** for the hybrid path, the caller may override each step's *instruction* text, but code ALWAYS (a) injects the data (fields + blocking results + retrieved cases) and (b) appends the JSON-schema contract. A caller-supplied instruction can never remove the JSON requirement or the grounding. When no override is supplied, a code default is used.
- **Same response schema.** `/adjudicate/hybrid` returns the same `AdjudicationResult` as `/adjudicate`, so the two are directly comparable and both work with `compare.py` / `evaluate.py`.
- **Advisory + grounded, unchanged:** genuine match with no precedent → risk-informed REVIEW (never auto-FLAG/CLEAR); cite only retrieved ids; risk required when `is_match`; temperature 0.0; pydantic-validated JSON with bounded retry.
- **Blocking checks are deterministic and grounding (not silent hard-stops in v1).** They compute hard facts and feed them to the LLM as inputs; they do NOT by themselves override the LLM verdict in this plan (a future plan may add hard-stops once measured). This keeps the LLM-decides model while grounding it.
- **All unit tests run offline** via injected fakes. No unit test requires Ollama.

## File Structure

```
app/blocking.py            # NEW: deterministic checks -> BlockingResult (pure, offline)
app/prompts_hybrid.py      # NEW: default instructions + code-locked JSON contract + data/blocking injection + overrides
app/pipeline_hybrid.py     # NEW: adjudicate_hybrid(case, overrides, *, llm, store, settings)
models/adjudication.py     # MODIFY: add BlockingCheck, BlockingResult, PromptOverrides, HybridAdjudicateRequest
app/api.py                 # MODIFY: add POST /adjudicate/hybrid (A path untouched)
compare.py                 # NEW (repo root): standalone A-vs-B comparison + history-scored verdict
tests/test_blocking.py             # NEW
tests/test_prompts_hybrid.py       # NEW
tests/test_pipeline_hybrid.py      # NEW
tests/test_api_hybrid.py           # NEW
tests/test_compare.py              # NEW
.gitignore                 # MODIFY: ignore compare.py data files (e.g. compare_data/, *.compare.json)
```

Current interfaces reused (from plan3, verified): `models.adjudication` (`CaseInput`, `ParsedCase`, `MatchQuality`, `RiskClassification`, `SimilarityJudgment`, `FinalDisposition`, `PrecedentRef`, `AdjudicationResult`); `app.pipeline.parse_case`, `_precedents`; `app.prompts` (`_case_block`, `_retrieved_block`, `RISK_CATEGORY_GUIDE`, `MAX_NOTES`); `app.llm.LLMClient.chat_json`; `rag.store.CorpusStore.query`; `app.deps.get_deps`/`Deps`; `app.api._check_api_key`; `ingest.ingest.load_rows`/`_parse_id`; `evaluate.expected_disposition`.

---

### Task 1: Deterministic blocking checks (`app/blocking.py`)

**Files:**
- Create: `app/blocking.py`
- Modify: `models/adjudication.py` (add `BlockingCheck`, `BlockingResult`)
- Test: `tests/test_blocking.py`

**Interfaces:**
- Produces:
  - `BlockingCheck(BaseModel)`: `name: str`, `result: Literal["pass","fail","unknown"]`, `detail: str`.
  - `BlockingResult(BaseModel)`: `checks: list[BlockingCheck]`, `summary: str`.
  - `run_blocking_checks(parsed: ParsedCase) -> BlockingResult` — deterministic, no LLM. Checks:
    - `entity_type`: infer person vs company for screened party and listed entity from name tokens (company markers: `inc, ltd, llc, s.a., gmbh, corp, limited, company, co, sa, plc, group`); `fail` if one is clearly a company and the other clearly a person, else `pass`/`unknown`.
    - `country_consistency`: compare screened country vs listing countries (normalized, case-insensitive); `fail` if both present and disjoint, `pass` if overlap, `unknown` if either missing.
    - `name_overlap`: token-overlap ratio between screened name and matched names; `pass` if ≥ 0.5 shared normalized tokens, `fail` if 0 shared and both present, else `unknown`.
    - `id_presence`: `pass` if the screened fields include an id/reference the listing also has (rare here) else `unknown` (kept simple; documented as best-effort).
  - `format_blocking(result: BlockingResult) -> str` — renders the checks for prompt injection.
- Consumes: `ParsedCase` (has `.search` dict, `.matched_names`, `.listing` dict).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_blocking.py
from models.adjudication import ParsedCase
from app.blocking import run_blocking_checks, format_blocking, BlockingResult


def _parsed(search_raw, matched, countries):
    return ParsedCase(search={"raw": search_raw}, matched_names=matched,
                      listing={"raw": "", "countries": countries, "listed_name": (matched[0] if matched else None),
                               "akas": [], "position": None, "notes": None},
                      query_text="q")


def test_entity_type_mismatch_company_vs_person_fails():
    p = _parsed("ACME TRADING LTD", ["John Michael Smith"], [])
    res = run_blocking_checks(p)
    et = next(c for c in res.checks if c.name == "entity_type")
    assert et.result == "fail"


def test_entity_type_company_vs_company_passes():
    p = _parsed("Global Horizon Trading Ltd", ["Global Horizon Trading Limited"], [])
    et = next(c for c in run_blocking_checks(p).checks if c.name == "entity_type")
    assert et.result == "pass"


def test_country_conflict_fails_when_disjoint():
    p = _parsed("ACME | COLOMBIA", ["ACME"], ["Mexico"])
    p.search = {"raw": "ACME", "Beneficiary Country": "Colombia"}
    cc = next(c for c in run_blocking_checks(p).checks if c.name == "country_consistency")
    assert cc.result == "fail"


def test_country_unknown_when_missing():
    p = _parsed("ACME", ["ACME"], [])
    cc = next(c for c in run_blocking_checks(p).checks if c.name == "country_consistency")
    assert cc.result == "unknown"


def test_name_overlap_pass_and_fail():
    p_pass = _parsed("John Michael Smith", ["Smith, John Michael"], [])
    assert next(c for c in run_blocking_checks(p_pass).checks if c.name == "name_overlap").result == "pass"
    p_fail = _parsed("Alpha Beta", ["Gamma Delta"], [])
    assert next(c for c in run_blocking_checks(p_fail).checks if c.name == "name_overlap").result == "fail"


def test_format_blocking_renders_all_checks():
    p = _parsed("ACME LTD", ["ACME LIMITED"], ["Brazil"])
    text = format_blocking(run_blocking_checks(p))
    for name in ["entity_type", "country_consistency", "name_overlap", "id_presence"]:
        assert name in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_blocking.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.blocking'`.

- [ ] **Step 3: Add schemas to `models/adjudication.py`**

```python
class BlockingCheck(BaseModel):
    name: str
    result: Literal["pass", "fail", "unknown"]
    detail: str


class BlockingResult(BaseModel):
    checks: list["BlockingCheck"] = Field(default_factory=list)
    summary: str = ""
```

- [ ] **Step 4: Write `app/blocking.py`**

```python
import re

from models.adjudication import BlockingCheck, BlockingResult, ParsedCase

_COMPANY_MARKERS = {
    "inc", "ltd", "llc", "sa", "gmbh", "corp", "corporation", "limited",
    "company", "co", "plc", "group", "holdings", "trading", "enterprises",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t}


def _looks_company(text: str) -> bool:
    return bool(_tokens(text) & _COMPANY_MARKERS)


def _search_country(search: dict) -> str:
    for k, v in search.items():
        if "country" in k.lower() and str(v).strip():
            return str(v).strip().lower()
    return ""


def _check_entity_type(parsed: ParsedCase) -> BlockingCheck:
    screened = parsed.search.get("raw", "")
    listed = " ".join(parsed.matched_names)
    s_co, l_co = _looks_company(screened), _looks_company(listed)
    if s_co != l_co and (screened and listed):
        kind = ("company", "individual") if s_co else ("individual", "company")
        return BlockingCheck(name="entity_type", result="fail",
                             detail=f"Screened party looks like a {kind[0]} but listed entity looks like a {kind[1]}.")
    return BlockingCheck(name="entity_type", result="pass" if (screened and listed) else "unknown",
                         detail="Entity types are consistent or indeterminate.")


def _check_country(parsed: ParsedCase) -> BlockingCheck:
    s_country = _search_country(parsed.search)
    l_countries = {c.lower() for c in (parsed.listing.get("countries") or [])}
    if not s_country or not l_countries:
        return BlockingCheck(name="country_consistency", result="unknown",
                             detail="Country missing on one or both sides; no comparison.")
    if s_country in l_countries:
        return BlockingCheck(name="country_consistency", result="pass",
                             detail=f"Country overlap confirmed ({s_country}).")
    return BlockingCheck(name="country_consistency", result="fail",
                         detail=f"No country overlap (screened: {s_country}; listing: {', '.join(sorted(l_countries))}).")


def _check_name_overlap(parsed: ParsedCase) -> BlockingCheck:
    s = _tokens(parsed.search.get("raw", ""))
    l = _tokens(" ".join(parsed.matched_names))
    if not s or not l:
        return BlockingCheck(name="name_overlap", result="unknown", detail="Name missing on one side.")
    shared = s & l
    ratio = len(shared) / max(1, min(len(s), len(l)))
    if not shared:
        return BlockingCheck(name="name_overlap", result="fail", detail="No shared name tokens.")
    if ratio >= 0.5:
        return BlockingCheck(name="name_overlap", result="pass",
                             detail=f"Shared name tokens: {', '.join(sorted(shared))}.")
    return BlockingCheck(name="name_overlap", result="unknown",
                         detail=f"Partial name overlap: {', '.join(sorted(shared))}.")


def _check_id_presence(parsed: ParsedCase) -> BlockingCheck:
    return BlockingCheck(name="id_presence", result="unknown",
                         detail="No structured identifier provided in the screened fields to compare.")


def run_blocking_checks(parsed: ParsedCase) -> BlockingResult:
    checks = [
        _check_entity_type(parsed),
        _check_country(parsed),
        _check_name_overlap(parsed),
        _check_id_presence(parsed),
    ]
    fails = [c.name for c in checks if c.result == "fail"]
    summary = ("Hard-fact conflicts on: " + ", ".join(fails)) if fails else "No hard-fact conflicts detected."
    return BlockingResult(checks=checks, summary=summary)


def format_blocking(result: BlockingResult) -> str:
    lines = [f"- {c.name}: {c.result.upper()} — {c.detail}" for c in result.checks]
    return "Deterministic blocking checks:\n" + "\n".join(lines) + f"\nSummary: {result.summary}"
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_blocking.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add app/blocking.py models/adjudication.py tests/test_blocking.py
git commit -m "feat: add deterministic blocking-check module"
```

---

### Task 2: Request schemas for configurable prompts (`models/adjudication.py`)

**Files:**
- Modify: `models/adjudication.py`
- Test: `tests/test_adjudication_schemas.py`

**Interfaces:**
- Produces:
  - `PromptOverrides(BaseModel)`: all optional `str | None = None` — `match_quality`, `risk_classification`, `similarity_judge`, `no_precedent_disposition`, `final_disposition`. (Each is an instruction override for that step.)
  - `HybridAdjudicateRequest(BaseModel)`: `case: CaseInput`, `prompts: PromptOverrides = PromptOverrides()`.

- [ ] **Step 1: Write the failing test (append to `tests/test_adjudication_schemas.py`)**

```python
def test_prompt_overrides_all_optional():
    from models.adjudication import PromptOverrides, HybridAdjudicateRequest, CaseInput
    o = PromptOverrides()
    assert o.match_quality is None and o.final_disposition is None
    req = HybridAdjudicateRequest(case=CaseInput(id="x"))
    assert req.case.id == "x"
    assert req.prompts.risk_classification is None


def test_hybrid_request_accepts_overrides():
    from models.adjudication import PromptOverrides, HybridAdjudicateRequest, CaseInput
    req = HybridAdjudicateRequest(
        case=CaseInput(id="x"),
        prompts=PromptOverrides(match_quality="Custom match instruction"),
    )
    assert req.prompts.match_quality == "Custom match instruction"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_adjudication_schemas.py::test_prompt_overrides_all_optional -v`
Expected: FAIL — cannot import `PromptOverrides`.

- [ ] **Step 3: Add to `models/adjudication.py`**

```python
class PromptOverrides(BaseModel):
    match_quality: str | None = None
    risk_classification: str | None = None
    similarity_judge: str | None = None
    no_precedent_disposition: str | None = None
    final_disposition: str | None = None


class HybridAdjudicateRequest(BaseModel):
    case: CaseInput
    prompts: PromptOverrides = Field(default_factory=PromptOverrides)
```

(Place `HybridAdjudicateRequest` after `CaseInput` and `PromptOverrides` are defined.)

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_adjudication_schemas.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add models/adjudication.py tests/test_adjudication_schemas.py
git commit -m "feat: add hybrid request + prompt-override schemas"
```

---

### Task 3: Hybrid prompts with overrides + locked contract (`app/prompts_hybrid.py`)

**Files:**
- Create: `app/prompts_hybrid.py`
- Test: `tests/test_prompts_hybrid.py`

**Interfaces:**
- Consumes: `_case_block`, `_retrieved_block`, `RISK_CATEGORY_GUIDE` from `app.prompts`; `format_blocking` from `app.blocking`; schemas.
- Produces (each returns `(system, user)`; `instruction` param overrides the default; blocking text is injected into `user`; the JSON contract is ALWAYS appended to `system` by code):
  - Default instruction constants: `DEFAULT_MATCH`, `DEFAULT_RISK`, `DEFAULT_SIMILARITY`, `DEFAULT_NO_PRECEDENT`, `DEFAULT_FINAL`.
  - JSON-contract constants appended by code: `CONTRACT_MATCH`, `CONTRACT_RISK`, `CONTRACT_SIMILARITY`, `CONTRACT_DISPOSITION`.
  - `match_quality_h(parsed, blocking, instruction=None)`, `risk_classification_h(parsed, blocking, instruction=None)`, `similarity_judge_h(parsed, retrieved, instruction=None)`, `no_precedent_disposition_h(parsed, match, risk, blocking, instruction=None)`, `final_disposition_h(parsed, match, risk, retrieved, judged, instruction=None)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_prompts_hybrid.py
from models.adjudication import (
    ParsedCase, MatchQuality, RiskClassification, SimilarityJudgment, BlockingResult, BlockingCheck,
)
from models.schemas import RetrievedCase
from app.prompts_hybrid import (
    match_quality_h, risk_classification_h, final_disposition_h, CONTRACT_MATCH,
)


def _parsed():
    return ParsedCase(search={"raw": "ACME CORP, COSTA RICA"}, matched_names=["Acme S.A."],
                      listing={"raw": "Reason: tax evasion", "listed_name": "Acme S.A.",
                               "countries": ["Costa Rica"], "akas": [], "position": None, "notes": "tax evasion"},
                      query_text="q", xml_score=98.0)


def _blocking():
    return BlockingResult(checks=[BlockingCheck(name="entity_type", result="fail", detail="company vs person")],
                          summary="Hard-fact conflicts on: entity_type")


def test_default_instruction_used_when_no_override():
    system, user = match_quality_h(_parsed(), _blocking(), instruction=None)
    assert "JSON" in system                    # contract always present
    assert CONTRACT_MATCH in system            # code-locked contract appended
    assert "entity_type: FAIL" in user         # blocking injected as facts
    assert "ACME CORP" in user                 # data injected


def test_override_replaces_instruction_but_keeps_contract():
    system, user = match_quality_h(_parsed(), _blocking(), instruction="MY CUSTOM RULES")
    assert "MY CUSTOM RULES" in system         # override applied
    assert CONTRACT_MATCH in system            # contract STILL appended (cannot be removed)
    assert '"is_match"' in system              # JSON schema still required


def test_risk_prompt_includes_full_listing_and_blocking():
    system, user = risk_classification_h(_parsed(), _blocking(), instruction=None)
    assert "tax evasion" in user               # raw listing surfaced
    assert "blocking" in user.lower()


def test_final_disposition_uses_given_risk():
    mq = MatchQuality(level="High", is_match=True, rationale="x")
    risk = RiskClassification(category="Adverse Media", level="Medium", rationale="news")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same")
    retrieved = [RetrievedCase(id="11", document="past", distance=0.3, metadata={"verdict": "likely_not_match"})]
    system, user = final_disposition_h(_parsed(), mq, risk, retrieved, sj, instruction=None)
    assert "Adverse Media" in user
    assert "11" in user
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts_hybrid.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Write `app/prompts_hybrid.py`**

```python
from app.prompts import _case_block, _retrieved_block, RISK_CATEGORY_GUIDE, MAX_NOTES
from app.blocking import format_blocking

# ---- Default instructions (the editable part; caller may override) ----
DEFAULT_MATCH = (
    "You are a watchlist/sanctions alert adjudication assistant. Decide whether the "
    "SCREENED PARTY and the MATCHED LISTED ENTITY are genuinely the same real-world "
    "entity. Weigh name similarity, entity type (person vs company), and country/"
    "address consistency. The deterministic blocking checks below are authoritative "
    "hard facts — respect them (e.g. a FAILED entity_type or country check is strong "
    "evidence against a match). The vendor score is a weak signal. Reason only from "
    "the provided fields and checks."
)
DEFAULT_RISK = (
    "You classify the RISK of a watchlist LISTING, independent of match/precedent — "
    "judge the listing on its own content. " + RISK_CATEGORY_GUIDE
)
DEFAULT_SIMILARITY = (
    "You compare a CURRENT alert against retrieved PAST adjudicated cases. Decide "
    "which past cases are genuinely comparable. Use ONLY the provided case_ids; never "
    "invent one. 'No comparable precedent' is a valid answer."
)
DEFAULT_NO_PRECEDENT = (
    "You produce an ADVISORY disposition for a genuine match with NO comparable "
    "precedent. Do NOT auto-FLAG or auto-CLEAR — recommend REVIEW. Set confidence by "
    "risk severity (high severity -> high-confidence REVIEW). Reason from the provided "
    "fields, blocking checks, and risk."
)
DEFAULT_FINAL = (
    "You produce an ADVISORY disposition for a human analyst using the match "
    "assessment, the GIVEN risk (do not re-derive it), the blocking checks, and the "
    "cited similar PAST decisions. Recommend FLAG, REVIEW, or CLEAR. Cite only "
    "provided case_ids. If all/most cited precedents are likely_not_match, lean "
    "CLEAR/REVIEW over FLAG unless risk severity is High -> then REVIEW. Prefer REVIEW "
    "when evidence is weak or conflicting."
)

# ---- Code-locked JSON contracts (ALWAYS appended; caller cannot remove) ----
CONTRACT_MATCH = (
    ' Respond with ONLY a JSON object: {"level": "High"|"Medium"|"Low", '
    '"is_match": true|false, "agreeing_fields": [..], "differing_fields": [..], '
    '"rationale": "..."}.'
)
CONTRACT_RISK = (
    ' Respond with ONLY a JSON object: {"category": one of the listed categories, '
    '"level": "High"|"Medium"|"Low", "rationale": "..."}.'
)
CONTRACT_SIMILARITY = (
    ' Respond with ONLY a JSON object: {"similar_case_ids": [ids from the list], '
    '"are_any_similar": true|false, "rationale": "..."}.'
)
CONTRACT_DISPOSITION = (
    ' Respond with ONLY a JSON object: {"disposition": "FLAG"|"REVIEW"|"CLEAR", '
    '"confidence": 0.0-1.0, "cited_case_ids": [ids], "rationale": "..."}.'
)


def _sys(instruction: str | None, default: str, contract: str) -> str:
    # Caller-supplied instruction (or default) + the code-locked contract, always.
    return (instruction or default) + contract


def match_quality_h(parsed, blocking, instruction=None):
    system = _sys(instruction, DEFAULT_MATCH, CONTRACT_MATCH)
    user = "Assess this alert:\n\n" + _case_block(parsed) + "\n\n" + format_blocking(blocking)
    return system, user


def risk_classification_h(parsed, blocking, instruction=None):
    system = _sys(instruction, DEFAULT_RISK, CONTRACT_RISK)
    raw = (parsed.listing.get("raw") or "")[:MAX_NOTES]
    user = (
        "Classify the risk of this listing:\n\n" + _case_block(parsed)
        + f"\n\nFull listing text (verbatim): {raw or 'n/a'}"
        + "\n\n" + format_blocking(blocking)
    )
    return system, user


def similarity_judge_h(parsed, retrieved, instruction=None):
    system = _sys(instruction, DEFAULT_SIMILARITY, CONTRACT_SIMILARITY)
    user = "CURRENT ALERT:\n" + _case_block(parsed) + "\n\nRETRIEVED PAST CASES:\n" + _retrieved_block(retrieved)
    return system, user


def no_precedent_disposition_h(parsed, match, risk, blocking, instruction=None):
    system = _sys(instruction, DEFAULT_NO_PRECEDENT, CONTRACT_DISPOSITION)
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH: level={match.level} is_match={match.is_match} rationale={match.rationale}"
        + f"\n\nRISK: category={risk.category} level={risk.level} rationale={risk.rationale}"
        + "\n\n" + format_blocking(blocking)
        + "\n\nNo comparable past case was found. Recommend REVIEW with a risk-justified confidence."
    )
    return system, user


def final_disposition_h(parsed, match, risk, retrieved, judged, instruction=None):
    system = _sys(instruction, DEFAULT_FINAL, CONTRACT_DISPOSITION)
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH: level={match.level} is_match={match.is_match} rationale={match.rationale}"
        + f"\n\nRISK (given): category={risk.category} level={risk.level} rationale={risk.rationale}"
        + f"\n\nSIMILARITY JUDGMENT: {judged.rationale}"
        + "\n\nRETRIEVED PAST CASES (judged comparable: "
        + f"{', '.join(judged.similar_case_ids) or 'none'}):\n" + _retrieved_block(retrieved)
    )
    return system, user
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts_hybrid.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/prompts_hybrid.py tests/test_prompts_hybrid.py
git commit -m "feat: add hybrid prompts (configurable instructions + locked contract + blocking)"
```

---

### Task 4: Hybrid pipeline (`app/pipeline_hybrid.py`)

**Files:**
- Create: `app/pipeline_hybrid.py`
- Test: `tests/test_pipeline_hybrid.py`

**Interfaces:**
- Consumes: `parse_case`, `_precedents` (from `app.pipeline`); `run_blocking_checks` (blocking); the `*_h` hybrid prompts; schemas; `PromptOverrides`.
- Produces: `adjudicate_hybrid(case, overrides, *, llm, store, settings) -> AdjudicationResult`.
  - Same gated control flow as `app.pipeline.adjudicate` (non-match→CLEAR; genuine→risk; Low→REVIEW; High/Med→RAG→similarity→REVIEW|final), but:
    - runs `run_blocking_checks(parsed)` up front and passes the result into the match/risk/no-precedent prompts;
    - uses the `*_h` prompts with `overrides.<step>` as the instruction;
    - stores the blocking summary in `result.trace` (so it's visible/comparable);
    - `CLEAR_CONFIDENCE = 0.9` reused for non-match.
  - `overrides` is a `PromptOverrides`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_pipeline_hybrid.py
from models.adjudication import CaseInput, PromptOverrides, AdjudicationResult
from models.schemas import RetrievedCase
from app.pipeline_hybrid import adjudicate_hybrid
from app.config import Settings


class FakeLLM:
    def __init__(self, outputs):
        self._o = list(outputs); self.calls = 0; self.systems = []
    def chat_json(self, system, user, schema):
        self.systems.append(system)
        out = self._o[self.calls]; self.calls += 1
        return schema.model_validate(out)


class FakeStore:
    def __init__(self, r): self._r = r; self.query_calls = 0
    def query(self, text, k, where=None): self.query_calls += 1; return self._r


def _s(): return Settings(_env_file=None)
def _case(): return CaseInput(id="H1", search_fields_value="ACME CORP,COSTA RICA",
                              xml_entity_name="Acme S.A.", xml_score=98.0,
                              xml_listing="Name: Acme S.A.  Reason: tax evasion.  Country: Costa Rica  ")
def _risk(cat="Adverse Media", lvl="Medium"): return {"category": cat, "level": lvl, "rationale": "r"}


def test_hybrid_full_path_populates_risk_and_blocking_trace():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        _risk(),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same"},
        {"disposition": "CLEAR", "confidence": 0.8, "cited_case_ids": ["11"], "rationale": "cleared"},
    ])
    res = adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore(retrieved), settings=_s())
    assert isinstance(res, AdjudicationResult)
    assert res.disposition == "CLEAR" and res.risk is not None
    assert any("blocking" in t.lower() for t in res.trace)      # blocking recorded
    assert llm.calls == 4


def test_hybrid_applies_prompt_override():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    overrides = PromptOverrides(match_quality="CUSTOM MATCH RULES XYZ")
    res = adjudicate_hybrid(_case(), overrides, llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "CLEAR"
    assert "CUSTOM MATCH RULES XYZ" in llm.systems[0]            # override reached the LLM
    assert '"is_match"' in llm.systems[0]                        # contract still appended


def test_hybrid_non_match_skips_risk():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "diff entity"}])
    res = adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=_s())
    assert res.disposition == "CLEAR" and res.risk is None and llm.calls == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline_hybrid.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Write `app/pipeline_hybrid.py`**

```python
from app.pipeline import parse_case, _precedents, CLEAR_CONFIDENCE
from app.blocking import run_blocking_checks
from app.prompts_hybrid import (
    match_quality_h, risk_classification_h, similarity_judge_h,
    no_precedent_disposition_h, final_disposition_h,
)
from models.adjudication import (
    AdjudicationResult, FinalDisposition, MatchQuality, RiskClassification, SimilarityJudgment,
)


def adjudicate_hybrid(case, overrides, *, llm, store, settings) -> AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    blocking = run_blocking_checks(parsed)
    trace.append(f"blocking: {blocking.summary}")

    mq: MatchQuality = llm.chat_json(*match_quality_h(parsed, blocking, overrides.match_quality), MatchQuality)
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    if not mq.is_match:
        trace.append("gate: not a genuine match -> CLEAR")
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=CLEAR_CONFIDENCE,
                                  match_quality=mq, risk=None,
                                  rationale="No genuine match to the listed entity — cleared. " + mq.rationale,
                                  trace=trace)

    risk: RiskClassification = llm.chat_json(
        *risk_classification_h(parsed, blocking, overrides.risk_classification), RiskClassification)
    trace.append(f"risk: category={risk.category} level={risk.level}")

    if mq.level == "Low":
        fd: FinalDisposition = llm.chat_json(
            *no_precedent_disposition_h(parsed, mq, risk, blocking, overrides.no_precedent_disposition),
            FinalDisposition)
        trace.append(f"gate: weak (Low) match -> REVIEW confidence={fd.confidence}")
        return AdjudicationResult(id=case.id, disposition="REVIEW", confidence=fd.confidence,
                                  match_quality=mq, risk=risk, precedents=[], cited_case_ids=[],
                                  rationale=fd.rationale, trace=trace)

    retrieved = store.query(parsed.query_text, settings.top_k)
    retrieved_ids = {r.id for r in retrieved}
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")

    sj: SimilarityJudgment = llm.chat_json(
        *similarity_judge_h(parsed, retrieved, overrides.similarity_judge), SimilarityJudgment)
    sj.similar_case_ids = [c for c in sj.similar_case_ids if c in retrieved_ids]
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")

    if not sj.are_any_similar:
        fd = llm.chat_json(
            *no_precedent_disposition_h(parsed, mq, risk, blocking, overrides.no_precedent_disposition),
            FinalDisposition)
        trace.append(f"gate: no comparable precedent -> REVIEW confidence={fd.confidence}")
        return AdjudicationResult(id=case.id, disposition="REVIEW", confidence=fd.confidence,
                                  match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
                                  cited_case_ids=[], rationale=fd.rationale, trace=trace)

    fd = llm.chat_json(
        *final_disposition_h(parsed, mq, risk, retrieved, sj, overrides.final_disposition), FinalDisposition)
    cited = [c for c in fd.cited_case_ids if c in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return AdjudicationResult(id=case.id, disposition=fd.disposition, confidence=fd.confidence,
                              match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
                              cited_case_ids=cited, rationale=fd.rationale, trace=trace)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline_hybrid.py -v`
Expected: PASS.

- [ ] **Step 5: Run full suite (A path must be unaffected)**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS (all prior tests still green; A pipeline untouched).

- [ ] **Step 6: Commit**

```bash
git add app/pipeline_hybrid.py tests/test_pipeline_hybrid.py
git commit -m "feat: add hybrid pipeline (blocking + configurable prompts)"
```

---

### Task 5: Hybrid endpoint (`POST /adjudicate/hybrid`)

**Files:**
- Modify: `app/api.py`
- Test: `tests/test_api_hybrid.py`

**Interfaces:**
- Consumes: `adjudicate_hybrid` (pipeline_hybrid); `HybridAdjudicateRequest` (schemas); existing `get_deps`, `_check_api_key`.
- Produces: `POST /adjudicate/hybrid` (body `HybridAdjudicateRequest`, response `AdjudicationResult`). The existing `/adjudicate` is NOT modified.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_hybrid.py
from dataclasses import dataclass
from fastapi.testclient import TestClient

from app.api import app
from app.deps import get_deps
from app.config import Settings
from models.adjudication import AdjudicationResult, MatchQuality


@dataclass
class FakeDeps:
    settings: object
    llm: object
    store: object


def teardown_function():
    app.dependency_overrides.clear()


def test_hybrid_endpoint_returns_result(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    result = AdjudicationResult(id="H1", disposition="CLEAR", confidence=0.9,
                               match_quality=mq, risk=None, rationale="c", trace=["blocking: none"])
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate_hybrid",
                        lambda case, overrides, *, llm, store, settings: result)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid",
                    json={"case": {"id": "H1", "xml_entity_name": "Acme"},
                          "prompts": {"match_quality": "custom"}})
    assert r.status_code == 200
    assert r.json()["disposition"] == "CLEAR"


def test_hybrid_endpoint_defaults_prompts(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    captured = {}
    import app.api as api_mod
    def fake(case, overrides, *, llm, store, settings):
        captured["ov"] = overrides
        return AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                  match_quality=mq, risk=None, rationale="c", trace=[])
    monkeypatch.setattr(api_mod, "adjudicate_hybrid", fake)
    client = TestClient(app)
    r = client.post("/adjudicate/hybrid", json={"case": {"id": "H2"}})
    assert r.status_code == 200
    assert captured["ov"].match_quality is None       # defaults when omitted
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api_hybrid.py -v`
Expected: FAIL — route missing.

- [ ] **Step 3: Add to `app/api.py`**

Add imports near the existing ones:
```python
from app.pipeline_hybrid import adjudicate_hybrid
from models.adjudication import HybridAdjudicateRequest
```

Add the endpoint (leave `/adjudicate` untouched):
```python
@app.post("/adjudicate/hybrid", response_model=AdjudicationResult)
def adjudicate_hybrid_endpoint(req: HybridAdjudicateRequest,
                               x_api_key: str | None = Header(default=None),
                               deps: Deps = Depends(get_deps)):
    _check_api_key(x_api_key, deps)
    return adjudicate_hybrid(req.case, req.prompts, llm=deps.llm, store=deps.store, settings=deps.settings)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api_hybrid.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/api.py tests/test_api_hybrid.py
git commit -m "feat: add POST /adjudicate/hybrid endpoint (A path untouched)"
```

---

### Task 6: Standalone comparison tool (`compare.py`)

**Files:**
- Create: `compare.py` (repo root)
- Modify: `.gitignore` (ignore comparison data files)
- Test: `tests/test_compare.py`

**Interfaces:**
- Consumes: `evaluate.expected_disposition` (reuse the historical-verdict mapping); `ingest.verdict.extract_verdict`, `ingest.parse.normalize_text` (to derive the historical verdict from a case's REMARKS when provided); stdlib `httpx`/`json`/`argparse`.
- Produces (pure functions unit-tested offline; `main()`/live-calling exercised in Task 7):
  - `compare_pair(resp_a: dict, resp_b: dict, expected: str | None) -> dict` — one comparison record: `id`, `a_disposition`, `b_disposition`, `agree: bool`, `diverged_fields: list[str]` (disposition/risk/confidence deltas), `expected`, `a_correct: bool|None`, `b_correct: bool|None`, `needs_review: bool` (True when they diverge AND `expected` is None/`unclear`).
  - `verdict(records: list[dict]) -> dict` — aggregate: `n`, `a_correct`, `b_correct`, `agree_count`, `divergences: list[id]`, `needs_review: list[id]`, `winner: "A"|"B"|"tie"|"insufficient"`, `summary: str`.
  - `main()` — argparse: `--input <jsonl of {case, response_a, response_b, [expected]}>` (paste mode) OR `--cases <xlsx> --url http://127.0.0.1:8000` (auto mode: calls both endpoints); prints the verdict and writes a report file. Report/data paths are gitignored.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_compare.py
from compare import compare_pair, verdict


def _resp(disp, conf=0.8, cat="Adverse Media"):
    return {"id": "1", "disposition": disp, "confidence": conf,
            "risk": {"category": cat, "level": "Medium"} if cat else None}


def test_compare_pair_agreement_and_correctness():
    rec = compare_pair(_resp("CLEAR"), _resp("CLEAR"), expected="CLEAR")
    assert rec["agree"] is True
    assert rec["a_correct"] is True and rec["b_correct"] is True
    assert rec["needs_review"] is False


def test_compare_pair_divergence_scored_against_expected():
    rec = compare_pair(_resp("CLEAR"), _resp("REVIEW"), expected="CLEAR")
    assert rec["agree"] is False
    assert rec["a_correct"] is True and rec["b_correct"] is False
    assert "disposition" in rec["diverged_fields"]
    assert rec["needs_review"] is False        # expected known -> no human needed


def test_compare_pair_divergence_without_expected_needs_review():
    rec = compare_pair(_resp("FLAG"), _resp("REVIEW"), expected=None)
    assert rec["agree"] is False
    assert rec["needs_review"] is True         # diverged + no reference -> human decides


def test_verdict_picks_winner():
    recs = [
        compare_pair(_resp("CLEAR"), _resp("REVIEW"), "CLEAR"),   # A right
        compare_pair(_resp("FLAG"), _resp("REVIEW"), "REVIEW"),   # B right
        compare_pair(_resp("REVIEW"), _resp("REVIEW"), "REVIEW"), # tie-correct
    ]
    v = verdict(recs)
    assert v["n"] == 3
    assert v["a_correct"] == 2 and v["b_correct"] == 2
    assert v["winner"] in ("A", "B", "tie")
    assert set(v["needs_review"]) == set()


def test_verdict_insufficient_when_no_expected():
    recs = [compare_pair(_resp("FLAG"), _resp("REVIEW"), None)]
    v = verdict(recs)
    assert v["winner"] == "insufficient"       # can't crown a winner with no reference
    assert v["needs_review"] == ["1"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_compare.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Write `compare.py`**

```python
"""Standalone A-vs-B comparison for the two adjudication endpoints.

NOT part of the serving app. Feed it cases (paste mode or auto mode); it compares
/adjudicate (A) vs /adjudicate/hybrid (B), scores each against the historical
analyst verdict where available, and prints a verdict plus a "needs human review"
list. Input/output data files are gitignored and stay local (they contain case
data — the app itself never logs). Code only is committed.
"""
import argparse
import json

from evaluate import expected_disposition
from ingest.verdict import extract_verdict
from ingest.parse import normalize_text


def _risk_cat(resp: dict):
    r = resp.get("risk")
    return (r or {}).get("category")


def compare_pair(resp_a: dict, resp_b: dict, expected: str | None) -> dict:
    da, db = resp_a.get("disposition"), resp_b.get("disposition")
    diverged = []
    if da != db:
        diverged.append("disposition")
    if _risk_cat(resp_a) != _risk_cat(resp_b):
        diverged.append("risk_category")
    if abs((resp_a.get("confidence") or 0) - (resp_b.get("confidence") or 0)) >= 0.25:
        diverged.append("confidence")
    agree = da == db
    a_correct = (da == expected) if expected else None
    b_correct = (db == expected) if expected else None
    needs_review = (not agree) and (expected is None)
    return {
        "id": resp_a.get("id") or resp_b.get("id"),
        "a_disposition": da, "b_disposition": db, "agree": agree,
        "diverged_fields": diverged, "expected": expected,
        "a_correct": a_correct, "b_correct": b_correct, "needs_review": needs_review,
    }


def verdict(records: list[dict]) -> dict:
    n = len(records)
    a_correct = sum(1 for r in records if r["a_correct"])
    b_correct = sum(1 for r in records if r["b_correct"])
    agree_count = sum(1 for r in records if r["agree"])
    divergences = [r["id"] for r in records if not r["agree"]]
    needs_review = [r["id"] for r in records if r["needs_review"]]
    scored = [r for r in records if r["expected"] is not None]
    if not scored:
        winner = "insufficient"
    elif a_correct > b_correct:
        winner = "A"
    elif b_correct > a_correct:
        winner = "B"
    else:
        winner = "tie"
    summary = (f"{n} cases: A correct {a_correct}, B correct {b_correct}, "
               f"agreed {agree_count}, diverged {len(divergences)}, "
               f"needs-review {len(needs_review)}. Winner: {winner}.")
    return {"n": n, "a_correct": a_correct, "b_correct": b_correct,
            "agree_count": agree_count, "divergences": divergences,
            "needs_review": needs_review, "winner": winner, "summary": summary}


def _expected_from_case(case: dict) -> str | None:
    remarks = normalize_text(case.get("remarks") or case.get("REMARKS") or "")
    if not remarks:
        return None
    label = extract_verdict(remarks).label
    return expected_disposition(label)


def _load_paste(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare /adjudicate (A) vs /adjudicate/hybrid (B).")
    parser.add_argument("--input", help="JSONL: {case, response_a, response_b, [expected]} per line (paste mode)")
    parser.add_argument("--cases", help="xlsx of cases to send to both endpoints (auto mode)")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API base url (auto mode)")
    parser.add_argument("--report", default="compare_data/report.json", help="output report (gitignored)")
    args = parser.parse_args()

    records = []
    if args.input:
        for row in _load_paste(args.input):
            expected = row.get("expected") or _expected_from_case(row.get("case", {}))
            records.append(compare_pair(row["response_a"], row["response_b"], expected))
    elif args.cases:
        import httpx
        from ingest.ingest import load_rows, _parse_id
        from app.api import row_to_caseinput
        for r in load_rows(args.cases):
            if _parse_id(r.get("ID")) is None:
                continue
            case = row_to_caseinput(r).model_dump()
            a = httpx.post(f"{args.url}/adjudicate", json=case, timeout=300).json()
            b = httpx.post(f"{args.url}/adjudicate/hybrid", json={"case": case}, timeout=300).json()
            expected = _expected_from_case({"REMARKS": r.get("REMARKS")})
            records.append(compare_pair(a, b, expected))
    else:
        parser.error("provide --input (paste mode) or --cases (auto mode)")

    v = verdict(records)
    print(v["summary"])
    print("Divergences:", v["divergences"])
    print("Needs human review:", v["needs_review"])
    import os
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"verdict": v, "records": records}, f, indent=2)
    print(f"Report written to {args.report} (gitignored)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Update `.gitignore`**

Append:
```
# Comparison tool data (contains case content — local only)
compare_data/
*.compare.jsonl
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_compare.py -v`
Expected: PASS.

- [ ] **Step 6: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS (everything green; A path untouched).

- [ ] **Step 7: Commit**

```bash
git add compare.py tests/test_compare.py .gitignore
git commit -m "feat: add standalone A-vs-B comparison tool (history-scored verdict)"
```

---

### Task 7: Operational verification + tag

**Files:** none (operational)

- [ ] **Step 1: Start the API** (background): `powershell -ExecutionPolicy Bypass -File scripts/run_api.ps1`; confirm `curl -s http://127.0.0.1:8000/health` → corpus_count 1271, and that `/docs` now shows both `/adjudicate` and `/adjudicate/hybrid`.

- [ ] **Step 2: Sanity-check the hybrid endpoint** — POST one case with a prompt override, confirm 200 + the `trace` contains a `blocking:` line:
```bash
curl -s -X POST http://127.0.0.1:8000/adjudicate/hybrid -H "Content-Type: application/json" -d '{"case":{"id":"h-1","search_fields_value":"Global Horizon Trading Ltd | Company","xml_entity_name":"GLOBAL HORIZON TRADING LIMITED","xml_best_name":"Global Horizon Trading Limited","xml_full_name":"Global Horizon Trading Limited","xml_score":95,"xml_listing":"Entity Type: Company. Reason: Regulatory / SOE - front company. Country: United Arab Emirates."},"prompts":{}}' | python -m json.tool
```
Expected: a valid `AdjudicationResult` with `trace[0]` starting `blocking:`.

- [ ] **Step 3: Run the comparison (auto mode) on a small holdout** — `python compare.py --cases data_inbox/history_export.xlsx --url http://127.0.0.1:8000` (optionally add a `--limit` if you implement one; otherwise Ctrl-C after enough cases, or point `--cases` at a small trimmed sheet). Record the printed verdict (winner, divergences, needs-review). This is A vs B, scored against historical verdicts.

- [ ] **Step 4: Stop the API, commit any doc note, and tag**
```bash
git tag -a v0.4.0-hybrid-compare -m "Add /adjudicate/hybrid (blocking checks + request-configurable prompts) and standalone compare.py; A path unchanged."
```

---

## Self-Review

**Design coverage (this conversation's agreed scope):**
- Current `/adjudicate` untouched → Global Constraints; only additive files/route. ✓
- Blocking checks (deterministic, before LLM, as grounding) → Task 1 + Task 4. ✓
- Full request-configurable prompts (all 5 steps) with code-locked JSON contract + data injection → Task 2 (`PromptOverrides`), Task 3 (`_sys` appends contract), Task 4 (overrides threaded). ✓
- Same response schema for comparability → Tasks 4/5 return `AdjudicationResult`. ✓
- No in-app PII logging; comparison in standalone tool with gitignored data → Task 6 + `.gitignore`. ✓
- Verdict = divergence view + scored-against-historical + needs-review list → Task 6 `compare_pair`/`verdict`. ✓
- Company policy retained (app logs nothing) → Global Constraints; `compare.py` is the only thing holding case data, and its files are gitignored/local. ✓

**Placeholder scan:** No TBD/TODO; all code steps complete. ✓

**Type consistency:** `BlockingResult`/`BlockingCheck` produced in Task 1, consumed in Tasks 3/4. `PromptOverrides` fields (`match_quality`, `risk_classification`, `similarity_judge`, `no_precedent_disposition`, `final_disposition`) match across Tasks 2/3/4. `adjudicate_hybrid(case, overrides, *, llm, store, settings)` signature identical in Task 4 (def), Task 5 (endpoint call), and its tests. Hybrid prompts return `(system, user)` like the A prompts. `compare_pair`/`verdict` signatures match across Task 6 tests and `main()`. Reuses `CLEAR_CONFIDENCE`, `parse_case`, `_precedents` from `app.pipeline` (unchanged), and `expected_disposition` from `evaluate` (unchanged). ✓

**Known/accepted (not in this plan):** blocking checks are grounding-only (no hard-stop override of the LLM) — a future plan can add hard-stops once measured; `id_presence` is a best-effort stub (no structured id in the current input); `compare.py` auto-mode has no `--limit` unless added (Task 7 notes the workaround). Base: builds on `plan3-decouple-risk`; if that branch is later merged to `master`, rebase Plan 4 accordingly.
