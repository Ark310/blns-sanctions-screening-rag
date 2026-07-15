# BLNS Local LLM — Plan 2: Adjudication Pipeline + API + Validation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a LexisNexis case into an advisory `FLAG` / `REVIEW` / `CLEAR` recommendation — with reasoning, cited historical precedents, and a confidence score — served over a local-network-only FastAPI + Swagger UI, plus an `evaluate.py` harness that measures agreement against the analysts' historical verdicts.

**Architecture:** A deterministic pipeline orchestrates three schema-constrained LLM judgments over the Plan-1 foundation. `adjudicate()` runs: (1) LLM match-quality gate — a clear non-match short-circuits to CLEAR; (2) for genuine matches, retrieve top-k similar past cases from Chroma; (3) LLM similarity-judge — if none are truly comparable, recommend REVIEW; (4) LLM final disposition with risk classification, cited case IDs, and confidence. FastAPI exposes it (single + batch), bound to the LAN only. Dependencies (LLM, store) are injected so all unit tests run offline with fakes.

**Tech Stack:** Python 3.11, FastAPI + uvicorn, pydantic v2, httpx, chromadb, openpyxl. Reuses Plan-1 modules: `app.llm.LLMClient`, `app.config.get_settings`, `rag.store.CorpusStore`, `rag.embeddings.Embedder`, `ingest.parse.*`, `ingest.ingest.load_rows/_parse_id`, `models.schemas.*`. LLM `qwen3:8b` + embeddings `bge-m3` via local Ollama.

## Global Constraints

- **Offline / LAN-only.** No outbound internet calls in code. The only network target is the local Ollama server at `http://127.0.0.1:11434`. The API binds to the configured host (`BLNS_HOST`, default `127.0.0.1`); LAN exposure is opt-in via config + a Windows Firewall rule scoped to `LocalSubnet`. Never expose to the internet.
- **Advisory only.** The system recommends; a human decides. Weak evidence / low confidence → recommend **REVIEW**, never a confident wrong FLAG/CLEAR.
- **Grounded, no hallucination.** Every LLM step returns schema-validated JSON (pydantic, with the Plan-1 retry). The model reasons ONLY over provided fields + retrieved cases. It must cite past-case IDs **only from the provided list** — never invent an ID. "No comparable precedent" is a valid answer.
- **No PII in logs.** Never log `search_fields_value`, listing text, or `remarks`. Log case ids, dispositions, counts only. API request/response bodies are returned to the caller but not written to server logs.
- **All unit tests run offline** via injected fakes (`FakeTransport` for the LLM, `fake_embedder` + tmp Chroma for the store). No unit test may require Ollama.
- **Confidence is a float in [0.0, 1.0].** Disposition is exactly one of `FLAG` / `REVIEW` / `CLEAR`. Levels are exactly `High` / `Medium` / `Low`.
- **Reuse, don't duplicate.** Build the RAG query text with the existing `ingest.parse.build_case_text` so a live case is embedded the same way the corpus was.

---

## File Structure

```
models/
  adjudication.py    # pydantic: CaseInput, ParsedCase, MatchQuality, SimilarityJudgment,
                     #           FinalDisposition, PrecedentRef, RiskClassification, AdjudicationResult
app/
  prompts.py         # match_quality_prompt, similarity_judge_prompt, final_disposition_prompt -> (system, user)
  pipeline.py        # parse_case(CaseInput) -> ParsedCase ; adjudicate(case, *, llm, store, settings) -> AdjudicationResult
  deps.py            # get_deps() lazy singletons (settings/llm/store) + require_api_key dependency
  api.py             # FastAPI app: /health /adjudicate /adjudicate/batch /corpus/stats /search  (+ Swagger /docs)
scripts/
  run_api.ps1        # launch uvicorn on configured host/port
  setup_firewall.ps1 # Windows Firewall inbound rule for the port, scoped to LocalSubnet
evaluate.py          # hold-out accuracy harness (offline-testable core + operational run)
tests/
  test_adjudication_schemas.py
  test_prompts.py
  test_pipeline.py
  test_deps.py
  test_api.py
  test_api_batch.py
  test_evaluate.py
```

---

### Task 1: Adjudication schemas (`models/adjudication.py`)

**Files:**
- Create: `models/adjudication.py`
- Test: `tests/test_adjudication_schemas.py`

**Interfaces:**
- Produces (all pydantic v2 `BaseModel`):
  - `CaseInput`: `id: str | None = None`, `search_fields: str | None = None`, `search_fields_value: str | None = None`, `xml_entity_name: str | None = None`, `xml_best_name: str | None = None`, `xml_full_name: str | None = None`, `xml_entity_score: float | None = None`, `xml_score: float | None = None`, `xml_listing: str | None = None`.
  - `ParsedCase`: `search: dict`, `matched_names: list[str]`, `listing: dict`, `query_text: str`, `xml_entity_score: float | None = None`, `xml_score: float | None = None`.
  - `MatchQuality`: `level: Literal["High","Medium","Low"]`, `is_match: bool`, `agreeing_fields: list[str] = []`, `differing_fields: list[str] = []`, `rationale: str`.
  - `SimilarityJudgment`: `similar_case_ids: list[str] = []`, `are_any_similar: bool`, `rationale: str`.
  - `RiskClassification`: `category: str`, `level: Literal["High","Medium","Low"]`.
  - `FinalDisposition` (LLM output): `disposition: Literal["FLAG","REVIEW","CLEAR"]`, `confidence: float` (`ge=0, le=1`), `risk_category: str`, `risk_level: Literal["High","Medium","Low"]`, `cited_case_ids: list[str] = []`, `rationale: str`.
  - `PrecedentRef`: `id: str`, `verdict: str`, `distance: float`, `snippet: str`.
  - `AdjudicationResult` (API response): `id: str | None = None`, `disposition: Literal["FLAG","REVIEW","CLEAR"]`, `confidence: float`, `match_quality: MatchQuality`, `risk: RiskClassification | None = None`, `similarity: SimilarityJudgment | None = None`, `precedents: list[PrecedentRef] = []`, `cited_case_ids: list[str] = []`, `rationale: str`, `trace: list[str] = []`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_adjudication_schemas.py
import pytest
from pydantic import ValidationError

from models.adjudication import (
    CaseInput, ParsedCase, MatchQuality, SimilarityJudgment,
    RiskClassification, FinalDisposition, PrecedentRef, AdjudicationResult,
)


def test_case_input_all_optional():
    c = CaseInput()
    assert c.search_fields is None and c.xml_score is None


def test_match_quality_literal_and_defaults():
    mq = MatchQuality(level="High", is_match=True, rationale="names align")
    assert mq.agreeing_fields == [] and mq.differing_fields == []
    with pytest.raises(ValidationError):
        MatchQuality(level="Very High", is_match=True, rationale="x")


def test_final_disposition_confidence_bounds():
    fd = FinalDisposition(disposition="FLAG", confidence=0.9, risk_category="PEP",
                          risk_level="High", rationale="r")
    assert fd.cited_case_ids == []
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="FLAG", confidence=1.5, risk_category="PEP",
                         risk_level="High", rationale="r")
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="MAYBE", confidence=0.5, risk_category="PEP",
                         risk_level="High", rationale="r")


def test_adjudication_result_composes():
    mq = MatchQuality(level="Low", is_match=False, rationale="different entity")
    res = AdjudicationResult(disposition="CLEAR", confidence=0.9, match_quality=mq,
                             rationale="not a match", trace=["match_quality=Low"])
    assert res.precedents == [] and res.cited_case_ids == []
    assert res.disposition == "CLEAR"


def test_parsed_case_and_precedent():
    pc = ParsedCase(search={"raw": "ACME"}, matched_names=["Acme Inc"],
                    listing={"raw": "x"}, query_text="q")
    assert pc.query_text == "q"
    p = PrecedentRef(id="1", verdict="likely_not_match", distance=0.3, snippet="s")
    assert p.id == "1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_adjudication_schemas.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'models.adjudication'`.

- [ ] **Step 3: Write `models/adjudication.py`**

```python
from typing import Literal

from pydantic import BaseModel, Field

Disposition = Literal["FLAG", "REVIEW", "CLEAR"]
Level = Literal["High", "Medium", "Low"]


class CaseInput(BaseModel):
    id: str | None = None
    search_fields: str | None = None
    search_fields_value: str | None = None
    xml_entity_name: str | None = None
    xml_best_name: str | None = None
    xml_full_name: str | None = None
    xml_entity_score: float | None = None
    xml_score: float | None = None
    xml_listing: str | None = None


class ParsedCase(BaseModel):
    search: dict
    matched_names: list[str]
    listing: dict
    query_text: str
    xml_entity_score: float | None = None
    xml_score: float | None = None


class MatchQuality(BaseModel):
    level: Level
    is_match: bool
    agreeing_fields: list[str] = Field(default_factory=list)
    differing_fields: list[str] = Field(default_factory=list)
    rationale: str


class SimilarityJudgment(BaseModel):
    similar_case_ids: list[str] = Field(default_factory=list)
    are_any_similar: bool
    rationale: str


class RiskClassification(BaseModel):
    category: str
    level: Level


class FinalDisposition(BaseModel):
    disposition: Disposition
    confidence: float = Field(ge=0.0, le=1.0)
    risk_category: str
    risk_level: Level
    cited_case_ids: list[str] = Field(default_factory=list)
    rationale: str


class PrecedentRef(BaseModel):
    id: str
    verdict: str
    distance: float
    snippet: str


class AdjudicationResult(BaseModel):
    id: str | None = None
    disposition: Disposition
    confidence: float
    match_quality: MatchQuality
    risk: RiskClassification | None = None
    similarity: SimilarityJudgment | None = None
    precedents: list[PrecedentRef] = Field(default_factory=list)
    cited_case_ids: list[str] = Field(default_factory=list)
    rationale: str
    trace: list[str] = Field(default_factory=list)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_adjudication_schemas.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add models/adjudication.py tests/test_adjudication_schemas.py
git commit -m "feat: add adjudication pipeline schemas"
```

---

### Task 2: Prompt builders (`app/prompts.py`)

**Files:**
- Create: `app/prompts.py`
- Test: `tests/test_prompts.py`

**Interfaces:**
- Consumes: `ParsedCase`, `MatchQuality`, `SimilarityJudgment` from `models.adjudication`; `RetrievedCase` from `models.schemas`.
- Produces (each returns `tuple[str, str]` = `(system, user)`):
  - `match_quality_prompt(parsed: ParsedCase) -> tuple[str, str]`
  - `similarity_judge_prompt(parsed: ParsedCase, retrieved: list[RetrievedCase]) -> tuple[str, str]`
  - `final_disposition_prompt(parsed: ParsedCase, match: MatchQuality, retrieved: list[RetrievedCase], judged: SimilarityJudgment) -> tuple[str, str]`
  - `MAX_NOTES = 2000` — module constant; listing notes are truncated to this length in prompts to bound token use.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_prompts.py
from models.adjudication import ParsedCase, MatchQuality, SimilarityJudgment
from models.schemas import RetrievedCase
from app.prompts import (
    match_quality_prompt, similarity_judge_prompt, final_disposition_prompt, MAX_NOTES,
)


def _parsed():
    return ParsedCase(
        search={"raw": "ACME CORP, COSTA RICA"},
        matched_names=["Acme Trabajo S.A."],
        listing={"listed_name": "Acme Trabajo S.A.", "countries": ["Costa Rica"],
                 "position": "under investigation", "notes": "tax evasion case", "akas": []},
        query_text="q", xml_score=98.0,
    )


def _retrieved():
    return [
        RetrievedCase(id="11", document="past tax evasion company", distance=0.31,
                      metadata={"verdict": "likely_not_match", "remarks": "different location"}),
        RetrievedCase(id="22", document="pep company germany", distance=0.55,
                      metadata={"verdict": "pep", "remarks": "positive match"}),
    ]


def test_match_quality_prompt_grounds_on_fields():
    system, user = match_quality_prompt(_parsed())
    assert "JSON" in system
    assert "ACME CORP" in user and "Acme Trabajo" in user
    assert "score" in user.lower()  # vendor score included as a signal


def test_similarity_prompt_lists_ids_and_forbids_invention():
    system, user = similarity_judge_prompt(_parsed(), _retrieved())
    assert "11" in user and "22" in user
    assert "only" in system.lower()  # only use provided IDs
    assert "likely_not_match" in user  # past verdicts shown


def test_final_disposition_prompt_includes_match_and_cases():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same pattern")
    system, user = final_disposition_prompt(_parsed(), mq, _retrieved(), sj)
    assert "FLAG" in system and "REVIEW" in system and "CLEAR" in system
    assert "High" in user  # match level surfaced
    assert "11" in user


def test_notes_truncated():
    parsed = _parsed()
    parsed.listing["notes"] = "x" * (MAX_NOTES + 500)
    _, user = match_quality_prompt(parsed)
    # the long notes must not appear in full
    assert "x" * (MAX_NOTES + 500) not in user
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.prompts'`.

- [ ] **Step 3: Write `app/prompts.py`**

```python
from models.adjudication import ParsedCase, MatchQuality, SimilarityJudgment
from models.schemas import RetrievedCase

MAX_NOTES = 2000


def _listing_block(listing: dict) -> str:
    notes = (listing.get("notes") or "")[:MAX_NOTES]
    lines = [
        f"Listed name: {listing.get('listed_name') or 'n/a'}",
        f"Listing countries: {', '.join(listing.get('countries') or []) or 'n/a'}",
        f"AKAs: {', '.join(listing.get('akas') or []) or 'n/a'}",
        f"Position: {listing.get('position') or 'n/a'}",
        f"Notes: {notes or 'n/a'}",
    ]
    return "\n".join(lines)


def _case_block(parsed: ParsedCase) -> str:
    return (
        f"Screened party fields: {parsed.search.get('raw') or 'n/a'}\n"
        f"Matched listed entity name(s): {', '.join(parsed.matched_names) or 'n/a'}\n"
        f"Vendor match score: {parsed.xml_score if parsed.xml_score is not None else 'n/a'}\n"
        f"{_listing_block(parsed.listing)}"
    )


def match_quality_prompt(parsed: ParsedCase) -> tuple[str, str]:
    system = (
        "You are a watchlist/sanctions alert adjudication assistant. Decide whether "
        "the incoming SCREENED PARTY and the MATCHED LISTED ENTITY are genuinely the "
        "same real-world entity. Weigh name similarity, entity type (person vs "
        "company), and country/city/address consistency. The vendor match score is a "
        "WEAK signal only — many true non-matches also score 98-100, so do not rely "
        "on it. Reason ONLY from the fields provided; do not use outside knowledge. "
        'Respond with ONLY a JSON object: {"level": "High"|"Medium"|"Low", '
        '"is_match": true|false, "agreeing_fields": [..], "differing_fields": [..], '
        '"rationale": "..."}. Set is_match=false when the entities are clearly not '
        "the same (e.g. a company screened against an individual, or a different "
        "location/name)."
    )
    user = "Assess this alert:\n\n" + _case_block(parsed)
    return system, user


def _retrieved_block(retrieved: list[RetrievedCase]) -> str:
    blocks = []
    for r in retrieved:
        verdict = r.metadata.get("verdict", "unknown")
        remarks = (r.metadata.get("remarks") or "")[:400]
        blocks.append(
            f"[case_id={r.id}] verdict={verdict} distance={r.distance:.3f}\n"
            f"  case: {r.document[:400]}\n"
            f"  analyst_remarks: {remarks}"
        )
    return "\n\n".join(blocks) if blocks else "(no past cases retrieved)"


def similarity_judge_prompt(parsed: ParsedCase, retrieved: list[RetrievedCase]) -> tuple[str, str]:
    system = (
        "You compare a CURRENT watchlist alert against retrieved PAST adjudicated "
        "cases. Decide which past cases are genuinely comparable — same or clearly "
        "analogous entity, pattern, and context — not merely superficially similar. "
        "Use ONLY the case_ids from the provided list; never invent an id. If none "
        "are genuinely comparable, return an empty list and are_any_similar=false. "
        'Respond with ONLY a JSON object: {"similar_case_ids": [ids from the list], '
        '"are_any_similar": true|false, "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + "\n\nRETRIEVED PAST CASES:\n" + _retrieved_block(retrieved)
    )
    return system, user


def final_disposition_prompt(parsed: ParsedCase, match: MatchQuality,
                             retrieved: list[RetrievedCase],
                             judged: SimilarityJudgment) -> tuple[str, str]:
    system = (
        "You produce an ADVISORY disposition for a human compliance analyst. Using "
        "the match assessment, the listing (for risk), and the cited similar PAST "
        "decisions, recommend one of FLAG, REVIEW, or CLEAR. Guidance: a genuine "
        "match to a high-risk listing (sanctions/BIS/terrorism, PEP, unauthorized "
        "bank, regulatory/SOE/FATF) → FLAG; medium or uncertain → REVIEW; low risk "
        "or a strong CLEAR precedent → CLEAR. Cite the past case_ids you relied on, "
        "using ONLY ids from the provided list. If the evidence is weak or "
        "conflicting, prefer REVIEW rather than a confident FLAG/CLEAR. Reason only "
        "from the provided facts and cited cases; never fabricate. Respond with ONLY "
        'a JSON object: {"disposition": "FLAG"|"REVIEW"|"CLEAR", "confidence": '
        '0.0-1.0, "risk_category": "...", "risk_level": "High"|"Medium"|"Low", '
        '"cited_case_ids": [ids], "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nSIMILARITY JUDGMENT: {judged.rationale}"
        + "\n\nCOMPARABLE PAST CASES:\n" + _retrieved_block(retrieved)
    )
    return system, user
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add app/prompts.py tests/test_prompts.py
git commit -m "feat: add adjudication prompt builders"
```

---

### Task 3: Case parsing (`app/pipeline.py` part 1)

**Files:**
- Create: `app/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `ingest.parse.parse_search_fields/parse_listing/build_case_text/normalize_text`; `CaseInput`, `ParsedCase`.
- Produces: `parse_case(case: CaseInput) -> ParsedCase` — mirrors `ingest.ingest.row_to_record`'s field extraction but for a `CaseInput` (no verdict), building `query_text` via `build_case_text` so a live case embeds the same way the corpus does.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pipeline.py
from models.adjudication import CaseInput
from app.pipeline import parse_case


def test_parse_case_builds_query_text_and_fields():
    case = CaseInput(
        search_fields="Beneficiary Name,Beneficiary Country",
        search_fields_value="ACME CORP,COSTA RICA",
        xml_entity_name="Acme Trabajo S.A.",
        xml_best_name="Acme Trabajo S.A.",
        xml_full_name="Acme Trabajo S.A.",
        xml_score=98.0,
        xml_listing="Entity   Name: Acme Trabajo S.A.   Reference No.:4200101   "
                    "Notes:tax evasion case.   Country: Costa Rica   ",
    )
    parsed = parse_case(case)
    assert parsed.search["raw"] == "ACME CORP, COSTA RICA"
    assert "Acme Trabajo S.A." in parsed.matched_names
    assert parsed.listing["listed_name"] == "Acme Trabajo S.A."
    assert "ACME CORP" in parsed.query_text and "tax evasion" in parsed.query_text.lower()
    assert parsed.xml_score == 98.0


def test_parse_case_handles_empty():
    parsed = parse_case(CaseInput())
    assert parsed.search["raw"] == ""
    assert parsed.matched_names == []
    assert parsed.query_text == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py::test_parse_case_builds_query_text_and_fields -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.pipeline'`.

- [ ] **Step 3: Write `parse_case` in `app/pipeline.py`**

```python
from ingest.parse import (
    normalize_text, parse_search_fields, parse_listing, build_case_text,
)
from models.adjudication import CaseInput, ParsedCase


def parse_case(case: CaseInput) -> ParsedCase:
    search = parse_search_fields(case.search_fields, case.search_fields_value)
    matched = [
        n for n in (
            normalize_text(case.xml_entity_name),
            normalize_text(case.xml_best_name),
            normalize_text(case.xml_full_name),
        ) if n
    ]
    listing = parse_listing(case.xml_listing)
    query_text = build_case_text(search, matched, listing)
    return ParsedCase(
        search=search,
        matched_names=list(dict.fromkeys(matched)),
        listing=listing,
        query_text=query_text,
        xml_entity_score=case.xml_entity_score,
        xml_score=case.xml_score,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add app/pipeline.py tests/test_pipeline.py
git commit -m "feat: add case parsing for the adjudication pipeline"
```

---

### Task 4: Adjudication pipeline (`app/pipeline.py` part 2)

**Files:**
- Modify: `app/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `LLMClient` (or any object with `chat_json(system, user, schema)`); `CorpusStore` (or any object with `query(text, k)`); `Settings`; the prompt builders; schemas.
- Produces: `adjudicate(case: CaseInput, *, llm, store, settings) -> AdjudicationResult`.
  - Constants: `CLEAR_CONFIDENCE = 0.9` (short-circuit non-match), `NO_PRECEDENT_CONFIDENCE = 0.5`.
  - Control flow:
    1. `parsed = parse_case(case)`.
    2. `mq = llm.chat_json(*match_quality_prompt(parsed), MatchQuality)`.
    3. If `not mq.is_match or mq.level == "Low"` → return CLEAR (confidence `CLEAR_CONFIDENCE`), no RAG, trace notes short-circuit.
    4. Else `retrieved = store.query(parsed.query_text, settings.top_k)`; build `PrecedentRef` list (snippet = first 200 chars of document).
    5. `sj = llm.chat_json(*similarity_judge_prompt(parsed, retrieved), SimilarityJudgment)`.
    6. If `not sj.are_any_similar` → return REVIEW (confidence `NO_PRECEDENT_CONFIDENCE`), trace notes no precedent.
    7. Else `fd = llm.chat_json(*final_disposition_prompt(parsed, mq, retrieved, sj), FinalDisposition)`; assemble result from `fd` (disposition, confidence, risk, cited ids filtered to the retrieved id set).

- [ ] **Step 1: Write the failing tests (append to `tests/test_pipeline.py`)**

```python
import json

from models.adjudication import CaseInput, AdjudicationResult
from models.schemas import RetrievedCase
from app.pipeline import adjudicate
from app.config import Settings


class FakeLLM:
    """Returns a queued pydantic-validated object per chat_json call, ignoring prompts."""
    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.calls = 0
    def chat_json(self, system, user, schema):
        payload = self._outputs[self.calls]
        self.calls += 1
        return schema.model_validate(payload)


class FakeStore:
    def __init__(self, retrieved):
        self._retrieved = retrieved
        self.query_calls = 0
    def query(self, text, k, where=None):
        self.query_calls += 1
        return self._retrieved


def _settings():
    return Settings(_env_file=None)


def _case():
    return CaseInput(id="X1", search_fields_value="ACME CORP,COSTA RICA",
                     xml_entity_name="Acme S.A.", xml_score=98.0,
                     xml_listing="Name: Acme S.A.   Notes:tax evasion.   Country: Costa Rica   ")


def test_short_circuit_clear_when_not_a_match():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "company vs individual"}])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert isinstance(res, AdjudicationResult)
    assert res.disposition == "CLEAR"
    assert store.query_calls == 0          # RAG skipped
    assert llm.calls == 1                    # only match-quality ran
    assert res.id == "X1"


def test_review_when_genuine_match_but_no_similar_precedent():
    retrieved = [RetrievedCase(id="9", document="unrelated", distance=0.9,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "names align"},
        {"similar_case_ids": [], "are_any_similar": False, "rationale": "no precedent"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert store.query_calls == 1
    assert llm.calls == 2                    # match + similarity, no final disposition
    assert len(res.precedents) == 1


def test_full_path_final_disposition():
    retrieved = [
        RetrievedCase(id="11", document="past tax evasion co", distance=0.30,
                      metadata={"verdict": "likely_not_match", "remarks": "different location"}),
    ]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same pattern"},
        {"disposition": "CLEAR", "confidence": 0.8, "risk_category": "Adverse Media",
         "risk_level": "Low", "cited_case_ids": ["11"], "rationale": "precedent cleared"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "CLEAR"
    assert res.confidence == 0.8
    assert res.risk.category == "Adverse Media"
    assert res.cited_case_ids == ["11"]
    assert llm.calls == 3


def test_cited_ids_filtered_to_retrieved_set():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "pep"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "a"},
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "b"},
        {"disposition": "FLAG", "confidence": 0.7, "risk_category": "PEP", "risk_level": "High",
         "cited_case_ids": ["11", "999-hallucinated"], "rationale": "c"},
    ])
    res = adjudicate(_case(), llm=llm, store=FakeStore(retrieved), settings=_settings())
    assert res.cited_case_ids == ["11"]      # invented id dropped
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py::test_short_circuit_clear_when_not_a_match -v`
Expected: FAIL — `ImportError: cannot import name 'adjudicate'`.

- [ ] **Step 3: Add `adjudicate` to `app/pipeline.py`**

```python
from models.adjudication import (
    AdjudicationResult, FinalDisposition, MatchQuality, PrecedentRef,
    RiskClassification, SimilarityJudgment,
)
from app.prompts import (
    match_quality_prompt, similarity_judge_prompt, final_disposition_prompt,
)

CLEAR_CONFIDENCE = 0.9
NO_PRECEDENT_CONFIDENCE = 0.5


def _precedents(retrieved) -> list[PrecedentRef]:
    out = []
    for r in retrieved:
        snippet = r.document[:200]
        out.append(PrecedentRef(
            id=r.id, verdict=r.metadata.get("verdict", "unknown"),
            distance=r.distance, snippet=snippet,
        ))
    return out


def adjudicate(case, *, llm, store, settings) -> AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)

    mq: MatchQuality = llm.chat_json(*match_quality_prompt(parsed), MatchQuality)
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    if not mq.is_match or mq.level == "Low":
        trace.append("gate: not a genuine match -> CLEAR (RAG skipped)")
        return AdjudicationResult(
            id=case.id, disposition="CLEAR", confidence=CLEAR_CONFIDENCE,
            match_quality=mq, rationale="No genuine match to the listed entity — cleared. "
            + mq.rationale, trace=trace,
        )

    retrieved = store.query(parsed.query_text, settings.top_k)
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")

    sj: SimilarityJudgment = llm.chat_json(
        *similarity_judge_prompt(parsed, retrieved), SimilarityJudgment
    )
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")

    if not sj.are_any_similar:
        trace.append("gate: genuine match but no comparable precedent -> REVIEW")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=NO_PRECEDENT_CONFIDENCE,
            match_quality=mq, similarity=sj, precedents=precedents,
            rationale="Genuine match but no comparable historical precedent — "
            "routed to human review.", trace=trace,
        )

    fd: FinalDisposition = llm.chat_json(
        *final_disposition_prompt(parsed, mq, retrieved, sj), FinalDisposition
    )
    retrieved_ids = {r.id for r in retrieved}
    cited = [cid for cid in fd.cited_case_ids if cid in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return AdjudicationResult(
        id=case.id, disposition=fd.disposition, confidence=fd.confidence,
        match_quality=mq, similarity=sj, precedents=precedents,
        risk=RiskClassification(category=fd.risk_category, level=fd.risk_level),
        cited_case_ids=cited, rationale=fd.rationale, trace=trace,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v`
Expected: PASS (6 passed total).

- [ ] **Step 5: Commit**

```bash
git add app/pipeline.py tests/test_pipeline.py
git commit -m "feat: add adjudication pipeline with gated LLM-judged RAG"
```

---

### Task 5: Dependencies & API-key auth (`app/deps.py`)

**Files:**
- Create: `app/deps.py`
- Test: `tests/test_deps.py`

**Interfaces:**
- Consumes: `get_settings`, `Settings` (config); `LLMClient`; `Embedder`; `CorpusStore`.
- Produces:
  - `Deps` (dataclass): `settings`, `llm`, `store`.
  - `build_deps(settings: Settings) -> Deps` — constructs real `LLMClient` + `Embedder` + `CorpusStore` from settings.
  - `get_deps() -> Deps` — lazy singleton wrapper over `build_deps(get_settings())` (cached so the store/model are built once).
  - `require_api_key(x_api_key, settings) -> None` — FastAPI dependency: if `settings.api_key` is set and non-empty, require the `X-API-Key` header to match; otherwise no-op. Raises `HTTPException(401)` on mismatch.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_deps.py
import pytest
from fastapi import HTTPException

from app.config import Settings
from app.deps import build_deps, require_api_key


def test_build_deps_constructs_components():
    s = Settings(_env_file=None)
    deps = build_deps(s)
    assert deps.settings is s
    assert deps.llm is not None and deps.store is not None


def test_require_api_key_noop_when_unset():
    s = Settings(_env_file=None, api_key="")
    # should not raise
    require_api_key(x_api_key=None, settings=s)


def test_require_api_key_enforced_when_set():
    s = Settings(_env_file=None, api_key="test-key")
    require_api_key(x_api_key="test-key", settings=s)  # ok
    with pytest.raises(HTTPException) as exc:
        require_api_key(x_api_key="wrong", settings=s)
    assert exc.value.status_code == 401
    with pytest.raises(HTTPException):
        require_api_key(x_api_key=None, settings=s)
```

Note: `build_deps` constructs a `CorpusStore`, which opens a Chroma client at `settings.chroma_dir`. That is offline (local disk) and safe in tests. It does NOT contact Ollama at construction time (LLMClient/Embedder only call out when used).

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_deps.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.deps'`.

- [ ] **Step 3: Write `app/deps.py`**

```python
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
    if settings.api_key:
        if x_api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_deps.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add app/deps.py tests/test_deps.py
git commit -m "feat: add API dependency wiring and API-key auth"
```

---

### Task 6: FastAPI app + core endpoints (`app/api.py`)

**Files:**
- Create: `app/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `Deps`, `get_deps`, `require_api_key` (deps); `adjudicate` (pipeline); `CaseInput`, `AdjudicationResult` (schemas).
- Produces: `app` (FastAPI instance) with:
  - `GET /health` → `{"status": "ok", "corpus_count": int}` (uses `deps.store.stats()`).
  - `POST /adjudicate` (body `CaseInput`, response `AdjudicationResult`) → calls `adjudicate(case, llm=deps.llm, store=deps.store, settings=deps.settings)`.
  - `GET /corpus/stats` → `deps.store.stats()`.
  - `GET /search?q=...&k=...` → list of `PrecedentRef` (debug retrieval; uses `deps.store.query`).
  - All routes depend on `require_api_key`. Deps come from `Depends(get_deps)` so tests override via `app.dependency_overrides`.
  - Swagger UI is automatic at `/docs`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api.py
from dataclasses import dataclass

from fastapi.testclient import TestClient

from app.api import app
from app.deps import get_deps
from app.config import Settings
from models.adjudication import AdjudicationResult, MatchQuality
from models.schemas import RetrievedCase


class FakeStore:
    def stats(self):
        return {"count": 3, "collection": "blns_history"}
    def query(self, text, k, where=None):
        return [RetrievedCase(id="11", document="past case doc", distance=0.3,
                              metadata={"verdict": "pep"})]


class FakeLLM:
    def chat_json(self, system, user, schema):
        # only used if a test drives /adjudicate through the real pipeline;
        # here we override the pipeline instead (see below), so unused.
        raise AssertionError("LLM should not be called in these tests")


@dataclass
class FakeDeps:
    settings: object
    llm: object
    store: object


def _client(monkeypatch, adjudicate_result=None):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=FakeLLM(), store=FakeStore())
    app.dependency_overrides[get_deps] = lambda: deps
    if adjudicate_result is not None:
        import app.api as api_mod
        monkeypatch.setattr(api_mod, "adjudicate",
                            lambda case, *, llm, store, settings: adjudicate_result)
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_health(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "corpus_count": 3}


def test_corpus_stats(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/corpus/stats")
    assert r.status_code == 200
    assert r.json()["count"] == 3


def test_search(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/search", params={"q": "tax evasion", "k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body[0]["id"] == "11" and body[0]["verdict"] == "pep"


def test_adjudicate(monkeypatch):
    mq = MatchQuality(level="Low", is_match=False, rationale="not same entity")
    result = AdjudicationResult(id="X1", disposition="CLEAR", confidence=0.9,
                               match_quality=mq, rationale="cleared", trace=[])
    client = _client(monkeypatch, adjudicate_result=result)
    r = client.post("/adjudicate", json={"id": "X1", "xml_entity_name": "Acme"})
    assert r.status_code == 200
    assert r.json()["disposition"] == "CLEAR"


def test_api_key_enforced(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None, api_key="test-key"),
                    llm=FakeLLM(), store=FakeStore())
    app.dependency_overrides[get_deps] = lambda: deps
    client = TestClient(app)
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"X-API-Key": "test-key"}).status_code == 200
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.api'`.

- [ ] **Step 3: Write `app/api.py`**

```python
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
    if deps.settings.api_key and x_api_key != deps.settings.api_key:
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
```

Note: the API-key check is done inline via `_check_api_key` (reading `deps.settings`) rather than the standalone `require_api_key` from Task 5, so a single `get_deps` override in tests controls both the components and the configured key. `require_api_key` from Task 5 remains available/unit-tested for reuse.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add app/api.py tests/test_api.py
git commit -m "feat: add FastAPI app with health/adjudicate/stats/search + Swagger"
```

---

### Task 7: Batch adjudication endpoint (`app/api.py` + xlsx mapping)

**Files:**
- Modify: `app/api.py`
- Test: `tests/test_api_batch.py`

**Interfaces:**
- Produces:
  - `row_to_caseinput(row: dict) -> CaseInput` (module-level in `app/api.py`) — maps an `ingest.ingest.load_rows` row dict (keyed by `HEADERS`) to a `CaseInput`.
  - `POST /adjudicate/batch` — accepts an uploaded `.xlsx` (`UploadFile`), reads rows with `ingest.ingest.load_rows` (skipping non-numeric-ID rows via `_parse_id`), adjudicates up to `max_rows` (query param, default 50, cap 500), returns `list[AdjudicationResult]`. Saves the upload to a temp file for `load_rows` (which needs a path), and deletes it afterward.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_batch.py
import io
from dataclasses import dataclass

import openpyxl
from fastapi.testclient import TestClient

from app.api import app, row_to_caseinput
from app.deps import get_deps
from app.config import Settings
from ingest.ingest import HEADERS
from models.adjudication import AdjudicationResult, MatchQuality


@dataclass
class FakeDeps:
    settings: object
    llm: object
    store: object


def _xlsx_bytes(n_valid=2, include_fragment=True):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(HEADERS)
    for i in range(n_valid):
        ws.append([1000 + i, 1, 1, "Beneficiary Name", f"ACME {i}",
                   "Acme S.A.", 98, "Acme S.A.", "Acme S.A.", 98,
                   "WC", "1/1/2026", "Name: Acme S.A.   Notes:x.   ", "REMARK"])
    if include_fragment:
        ws.append(["spillover listing text", "remark tail"] + [None] * (len(HEADERS) - 2))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_row_to_caseinput_maps_fields():
    row = {h: None for h in HEADERS}
    row["ID"] = 1000
    row["SEARCH_FIELDS_VALUE"] = "ACME"
    row["XML_ENTITY_NAME"] = "Acme S.A."
    row["XML_SCORE"] = 98
    ci = row_to_caseinput(row)
    assert ci.id == "1000" and ci.search_fields_value == "ACME"
    assert ci.xml_entity_name == "Acme S.A." and ci.xml_score == 98.0


def test_batch_adjudicates_valid_rows_only(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    files = {"file": ("cases.xlsx", _xlsx_bytes(n_valid=2, include_fragment=True),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    r = client.post("/adjudicate/batch", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2                    # fragment row skipped
    assert {b["id"] for b in body} == {"1000", "1001"}
    app.dependency_overrides.clear()


def test_batch_respects_max_rows(monkeypatch):
    deps = FakeDeps(settings=Settings(_env_file=None), llm=object(), store=object())
    app.dependency_overrides[get_deps] = lambda: deps
    mq = MatchQuality(level="Low", is_match=False, rationale="x")
    import app.api as api_mod
    monkeypatch.setattr(api_mod, "adjudicate", lambda case, *, llm, store, settings:
                        AdjudicationResult(id=case.id, disposition="CLEAR", confidence=0.9,
                                           match_quality=mq, rationale="c", trace=[]))
    client = TestClient(app)
    files = {"file": ("cases.xlsx", _xlsx_bytes(n_valid=5, include_fragment=False),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    r = client.post("/adjudicate/batch", params={"max_rows": 3}, files=files)
    assert r.status_code == 200
    assert len(r.json()) == 3
    app.dependency_overrides.clear()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api_batch.py -v`
Expected: FAIL — `ImportError: cannot import name 'row_to_caseinput'`.

- [ ] **Step 3: Add batch support to `app/api.py`**

Add these imports at the top of `app/api.py`:

```python
import os
import tempfile

from fastapi import UploadFile

from ingest.ingest import HEADERS, load_rows, _parse_id
```

Add the mapping helper and endpoint:

```python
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
        tmp.write(file.file.read())
        tmp.close()
        rows = load_rows(tmp.name)
    finally:
        os.unlink(tmp.name)

    results: list[AdjudicationResult] = []
    for row in rows:
        if _parse_id(row.get("ID")) is None:
            continue
        if len(results) >= max_rows:
            break
        case = row_to_caseinput(row)
        results.append(adjudicate(case, llm=deps.llm, store=deps.store, settings=deps.settings))
    return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api_batch.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add app/api.py tests/test_api_batch.py
git commit -m "feat: add batch xlsx adjudication endpoint"
```

---

### Task 8: Validation harness (`evaluate.py`)

**Files:**
- Create: `evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `load_rows`, `_parse_id`, `row_to_record` (ingest); `row_to_caseinput` (api); `adjudicate` (pipeline); `extract_verdict` (verdict); `Embedder`, `CorpusStore` (rag); `get_settings`, `LLMClient`.
- Produces:
  - `expected_disposition(verdict_label: str) -> str` — maps a historical verdict label to a disposition for comparison: `likely_not_match → CLEAR`, `likely_match → FLAG`, `pep → REVIEW`, `unclear → REVIEW`.
  - `agreement_report(pairs: list[tuple[str, str]]) -> dict` — given `(expected, predicted)` pairs, returns `{"n": int, "agree": int, "agreement_rate": float, "confusion": dict}` where confusion maps `"expected->predicted"` to counts.
  - `run_evaluation(source_path, holdout_n, settings, *, llm=None, embedder=None) -> dict` (operational; not required in unit tests) — samples `holdout_n` valid rows, builds a TEMP Chroma collection from the remaining rows (leakage-free), adjudicates the held-out rows against it, and returns an `agreement_report` plus per-case rows. Uses a deterministic holdout (first N by row order) so runs are reproducible.
  - `main()` — argparse CLI: `--source` (default `data_inbox/history_export.xlsx`), `--holdout` (default 25).
- The pure functions (`expected_disposition`, `agreement_report`) are unit-tested offline; `run_evaluation`/`main` are exercised in the operational Task 9 run.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_evaluate.py
from evaluate import expected_disposition, agreement_report


def test_expected_disposition_mapping():
    assert expected_disposition("likely_not_match") == "CLEAR"
    assert expected_disposition("likely_match") == "FLAG"
    assert expected_disposition("pep") == "REVIEW"
    assert expected_disposition("unclear") == "REVIEW"
    assert expected_disposition("something_else") == "REVIEW"  # safe default


def test_agreement_report_counts():
    pairs = [("CLEAR", "CLEAR"), ("CLEAR", "REVIEW"), ("FLAG", "FLAG"), ("REVIEW", "REVIEW")]
    rep = agreement_report(pairs)
    assert rep["n"] == 4
    assert rep["agree"] == 3
    assert abs(rep["agreement_rate"] - 0.75) < 1e-9
    assert rep["confusion"]["CLEAR->REVIEW"] == 1
    assert rep["confusion"]["CLEAR->CLEAR"] == 1


def test_agreement_report_empty():
    rep = agreement_report([])
    assert rep["n"] == 0 and rep["agreement_rate"] == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_evaluate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evaluate'`.

- [ ] **Step 3: Write `evaluate.py`**

```python
import argparse

from app.config import get_settings
from app.deps import build_deps
from app.pipeline import adjudicate
from app.api import row_to_caseinput
from ingest.ingest import HEADERS, load_rows, _parse_id, row_to_record
from ingest.verdict import extract_verdict
from ingest.parse import normalize_text
from models.schemas import CaseRecord
from rag.embeddings import Embedder
from rag.store import CorpusStore

_MAP = {
    "likely_not_match": "CLEAR",
    "likely_match": "FLAG",
    "pep": "REVIEW",
    "unclear": "REVIEW",
}


def expected_disposition(verdict_label: str) -> str:
    """Map a historical analyst verdict label to a disposition for comparison."""
    return _MAP.get(verdict_label, "REVIEW")


def agreement_report(pairs) -> dict:
    n = len(pairs)
    agree = sum(1 for e, p in pairs if e == p)
    confusion: dict = {}
    for e, p in pairs:
        key = f"{e}->{p}"
        confusion[key] = confusion.get(key, 0) + 1
    return {
        "n": n,
        "agree": agree,
        "agreement_rate": (agree / n) if n else 0.0,
        "confusion": confusion,
    }


def run_evaluation(source_path, holdout_n, settings, *, llm=None, embedder=None) -> dict:
    rows = [r for r in load_rows(source_path) if _parse_id(r.get("ID")) is not None]
    holdout = rows[:holdout_n]
    corpus_rows = rows[holdout_n:]

    embedder = embedder or Embedder(settings.ollama_base_url, settings.embed_model)
    if llm is None:
        deps = build_deps(settings)
        llm = deps.llm

    # Build a leakage-free temp collection from the non-holdout rows.
    eval_collection = f"{settings.collection_name}_eval"
    store = CorpusStore(settings.chroma_dir, eval_collection, embedder)
    records = []
    for r in corpus_rows:
        rec = row_to_record(r)  # heuristic verdict labeling (offline)
        if rec.document.strip():
            records.append(rec)
    store.upsert(records)

    pairs = []
    per_case = []
    for r in holdout:
        expected = expected_disposition(extract_verdict(normalize_text(r.get("REMARKS"))).label)
        case = row_to_caseinput(r)
        result = adjudicate(case, llm=llm, store=store, settings=settings)
        pairs.append((expected, result.disposition))
        per_case.append({"id": case.id, "expected": expected,
                         "predicted": result.disposition, "confidence": result.confidence})

    report = agreement_report(pairs)
    report["per_case"] = per_case
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate adjudication vs historical verdicts.")
    parser.add_argument("--source", default="data_inbox/history_export.xlsx")
    parser.add_argument("--holdout", type=int, default=25)
    args = parser.parse_args()
    settings = get_settings()
    report = run_evaluation(args.source, args.holdout, settings)
    print(f"Holdout: {report['n']} cases")
    print(f"Agreement with historical verdicts: {report['agree']}/{report['n']} "
          f"= {report['agreement_rate']:.1%}")
    print("Confusion (expected->predicted):")
    for k, v in sorted(report["confusion"].items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_evaluate.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Run the full unit suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS (all Plan-1 + Plan-2 tests green).

- [ ] **Step 6: Commit**

```bash
git add evaluate.py tests/test_evaluate.py
git commit -m "feat: add validation harness (agreement vs historical verdicts)"
```

---

### Task 9: Run scripts, firewall lockdown, README, and real end-to-end bring-up

**Files:**
- Create: `scripts/run_api.ps1`, `scripts/setup_firewall.ps1`
- Modify: `README.md`

**Interfaces:**
- Consumes: `get_settings` (for host/port defaults in docs); the running Ollama server + built corpus from Plan 1.
- Produces: an operational, LAN-only API you can drive from Swagger, and a documented run/lockdown procedure.

- [ ] **Step 1: Write `scripts/run_api.ps1`**

```powershell
# Launch the BLNS adjudication API (LAN-only). Host/port come from .env
# (BLNS_HOST / BLNS_PORT); default 127.0.0.1:8000 (localhost only).
# To expose on the LAN, set BLNS_HOST to the machine's LAN IP (or 0.0.0.0)
# in .env AND run scripts/setup_firewall.ps1 once.
$ErrorActionPreference = "Stop"
$venvPy = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$blnsHost = if ($env:BLNS_HOST) { $env:BLNS_HOST } else { "127.0.0.1" }
$blnsPort = if ($env:BLNS_PORT) { $env:BLNS_PORT } else { "8000" }
Write-Host "Starting BLNS API on http://$blnsHost`:$blnsPort  (Swagger at /docs)"
& $venvPy -m uvicorn app.api:app --host $blnsHost --port $blnsPort
```

- [ ] **Step 2: Write `scripts/setup_firewall.ps1`**

```powershell
# Add a Windows Firewall inbound rule so the BLNS API is reachable on the
# LOCAL SUBNET only (never the internet). Run once, as Administrator.
# Removes any prior rule of the same name first (idempotent).
$ErrorActionPreference = "Stop"
$port = if ($env:BLNS_PORT) { $env:BLNS_PORT } else { "8000" }
$ruleName = "BLNS API (LAN only) TCP $port"
Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow `
    -Protocol TCP -LocalPort $port -RemoteAddress LocalSubnet -Profile Any
Write-Host "Firewall rule '$ruleName' added: inbound TCP $port allowed from LocalSubnet only."
Write-Host "Remember to set BLNS_HOST to this machine's LAN IP (or 0.0.0.0) in .env for LAN access."
```

- [ ] **Step 3: Update `README.md`** — add a "Run the adjudication API (Plan 2)" section

Append to `README.md`:

```markdown
## Run the adjudication API (Plan 2)

Prerequisites: models pulled (`scripts/bring_up.ps1`) and the corpus built
(`python -m ingest.ingest --path data_inbox`).

1. Start the API (localhost by default):
   `powershell scripts/run_api.ps1`
2. Open Swagger UI: http://127.0.0.1:8000/docs
   - `POST /adjudicate` — paste one case's fields, get an advisory
     FLAG/REVIEW/CLEAR with reasoning, cited precedents, and confidence.
   - `POST /adjudicate/batch` — upload an `.xlsx`, get results for each row.
   - `GET /search` — inspect what the RAG layer retrieves for a query.

### LAN-only exposure (optional)
The API is advisory and must never be internet-facing. To reach it from other
machines on your local network:
1. In `.env`, set `BLNS_HOST` to this machine's LAN IP (or `0.0.0.0`).
2. Run once as Administrator: `powershell scripts/setup_firewall.ps1`
   (opens the port to `LocalSubnet` only).
3. Optionally set `BLNS_API_KEY` in `.env`; clients then send `X-API-Key`.

### Measure accuracy
`python evaluate.py --holdout 25` — holds out N historical cases, rebuilds a
leakage-free corpus from the rest, adjudicates the held-out cases, and reports
agreement with the analysts' historical verdicts.

> Note: `GET /search` and adjudication responses include counterparty/listing
> text (PII). Do not redirect API output into shared or committed logs.
```

- [ ] **Step 4: Start the API and verify Swagger + health (real Ollama, real corpus)**

Run (background): `powershell -ExecutionPolicy Bypass -File scripts/run_api.ps1`
Then:
```bash
curl -s http://127.0.0.1:8000/health
```
Expected: `{"status":"ok","corpus_count":1271}` (or your corpus size). Confirm `http://127.0.0.1:8000/docs` renders the Swagger UI.

- [ ] **Step 5: Adjudicate a real sample case end-to-end**

Take one row from the source data (e.g. the film-school PEP case or a Transportes tax-evasion case) and POST it:
```bash
curl -s -X POST http://127.0.0.1:8000/adjudicate -H "Content-Type: application/json" -d '{
  "id":"sample-1",
  "search_fields":"Beneficiary Name,Beneficiary Country,Beneficiary City",
  "search_fields_value":"TRANSPORTES DEL SOL SOCIEDAD ANONIMA,COSTA RICA,SAN JOSE",
  "xml_entity_name":"Transportes del Sol, S.A.",
  "xml_best_name":"Transportes del Sol, S.A.",
  "xml_full_name":"Transportes del Sol, S.A.",
  "xml_score":98,
  "xml_listing":"Entity   Name: Transportes del Sol, S.A.   Reference No.:4200101   Notes:raided for alleged tax evasion.   Country: Costa Rica   Position: Under investigation for tax evasion.  "
}'
```
Expected: a JSON `AdjudicationResult` with a `disposition`, `confidence`, `match_quality`, `precedents` citing real corpus ids, `rationale`, and a `trace` showing the path taken. Eyeball that the reasoning is grounded and the cited ids are real. (Reasoning quality is qualitative here; the systematic measurement is Step 7.)

- [ ] **Step 6: Verify the batch endpoint on a small slice**

Copy the first ~5 rows of the source into a small `.xlsx` (or reuse the full file with `max_rows=5`) and POST to `/adjudicate/batch?max_rows=5` via Swagger or curl (`-F file=@...`). Expected: a list of 5 `AdjudicationResult`s. Confirm no server-side crash and no PII in the server's stdout.

- [ ] **Step 7: Run the accuracy harness**

Run: `python evaluate.py --holdout 25`
Expected: prints an agreement rate vs. historical verdicts + a confusion breakdown. Record the number — this is the baseline you use to decide whether to keep this approach. (A run may take several minutes: it builds a temp eval corpus and makes ~1-3 LLM calls per held-out case.)

- [ ] **Step 8: Stop the API, commit, and tag**

Stop the background API process. Then:
```bash
git add scripts/run_api.ps1 scripts/setup_firewall.ps1 README.md
git commit -m "feat: add API run/firewall scripts and Plan 2 run docs"
git tag v0.2.0-adjudication
```

Note: `storage/` (including the `_eval` collection) and `.env` remain gitignored.

---

## Self-Review

**Spec coverage (Plan 2 portion of spec §§3,4,7,8):**
- §3 pipeline: match-quality gate → RAG → similarity judge → final disposition → FLAG/REVIEW/CLEAR → Tasks 2,3,4. ✓
- §3 advisory + abstain-to-REVIEW on weak evidence/no precedent → Task 4 (NO_PRECEDENT → REVIEW; prompt guidance). ✓
- §4 anti-hallucination: schema-validated JSON (Plan-1 retry), cite-only-provided-ids (Task 4 filters cited ids to retrieved set; prompts forbid invention), short-circuit gate, low temperature (settings default 0.0) → Tasks 2,4. ✓
- §7 API endpoints /adjudicate, /adjudicate/batch, /health, /corpus/stats, /search + Swagger → Tasks 6,7. ✓
- §7 LAN lockdown: configurable host bind + Windows Firewall LocalSubnet rule + optional X-API-Key → Tasks 5,6,9. ✓
- §7 no outbound internet calls → Global Constraints; only Ollama local + Chroma local used. ✓
- §8 evaluate.py hold-out vs historical verdicts, agreement report → Task 8; operational run Task 9 Step 7. ✓
- Reuse build_case_text for symmetric query embedding → Task 3. ✓

**Placeholder scan:** No TBD/TODO; every code step has complete code. ✓

**Type consistency:** `CaseInput`, `ParsedCase`, `MatchQuality`, `SimilarityJudgment`, `FinalDisposition`, `RiskClassification`, `PrecedentRef`, `AdjudicationResult` used consistently across Tasks 1–9. `adjudicate(case, *, llm, store, settings)` signature identical in pipeline (Task 4), api (Tasks 6,7), evaluate (Task 8). `store.query(text, k)` matches Plan-1 `CorpusStore.query(text, k, where=None)`. `llm.chat_json(system, user, schema)` matches Plan-1 `LLMClient.chat_json`. `load_rows`/`_parse_id`/`HEADERS`/`row_to_record` imported from Plan-1 `ingest.ingest` as they exist. `Settings(_env_file=None, api_key=...)` uses the pydantic field name (init kwargs are field names, not env-prefixed). ✓

**Known follow-ups (not blocking Plan 2):** the `evaluate.py` expected-disposition mapping is a heuristic proxy (historical REMARKS aren't clean FLAG/REVIEW/CLEAR labels) — the agreement rate is directional, not ground truth; documented in Task 9 Step 7. `require_api_key` (Task 5) is unit-tested and available but the API uses an inline `_check_api_key` reading `deps.settings` so one dependency override controls tests.
