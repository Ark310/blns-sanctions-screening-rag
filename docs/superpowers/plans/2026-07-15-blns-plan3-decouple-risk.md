# BLNS Local LLM — Plan 3: Decouple Risk Classification + Disposition Tuning

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make risk classification an unconditional LLM step that runs for every genuine match (so no-precedent cases stop collapsing to an identical `REVIEW / 0.5 / risk:null`), add the missing `Adverse Media`/`Other` risk categories, enforce a "risk-required-when-matched" invariant, and tune the disposition to respect clearing precedents.

**Architecture:** Insert a dedicated `RISK CLASSIFICATION` LLM step immediately after a genuine match verdict and before the RAG/precedent gate. All `is_match:true` paths (weak `Low`, no-precedent, with-precedent) now carry a populated `risk`. No-precedent and weak matches produce a risk-informed **REVIEW** with model-derived (varying) confidence — never auto-FLAG or auto-CLEAR. The with-precedent branch keeps the LLM final disposition (can FLAG/REVIEW/CLEAR) and gains a precedent-consensus rule. Enforced by a pydantic model-validator.

**Tech Stack:** Unchanged — Python 3.11, FastAPI, pydantic v2, Ollama (`qwen3:8b` + `bge-m3`), Chroma. This plan touches `models/adjudication.py`, `app/prompts.py`, `app/pipeline.py`, their tests, `evaluate.py` docs, and `README.md`.

## Global Constraints

- **Offline / LAN-only.** Only local Ollama (`http://127.0.0.1:11434`) + local Chroma. No outbound calls.
- **Advisory.** A genuine match with no precedent is **never auto-FLAGged and never auto-CLEARed** — it is a risk-informed REVIEW. Weak evidence → REVIEW.
- **Risk invariant.** `risk` (category + level) MUST be populated whenever `match_quality.is_match == true`, on every branch. A non-match (`is_match == false`) carries `risk = null`. Enforced by a pydantic `@model_validator` on `AdjudicationResult` + a test (a code invariant, not an LLM retry).
- **Confidence varies per case** — derived from the LLM risk/disposition reasoning, never a hardcoded constant. The only remaining constant is the non-match CLEAR (`CLEAR_CONFIDENCE = 0.9`), which is a deterministic non-match outcome.
- **Risk taxonomy (exact 6 values):** `Sanctions/BIS/Terrorism`, `PEP`, `Unauthorized Bank`, `Regulatory/SOE/FATF`, `Adverse Media`, `Other`. Each with severity `High`/`Medium`/`Low`.
- **Grounding / anti-hallucination unchanged:** every LLM step returns pydantic-validated JSON (bounded retry via `LLMClient.chat_json`); cite only IDs from the retrieved set; reason only from provided fields + retrieved cases; temperature 0.0.
- **All unit tests run offline** via injected `FakeLLM`/`FakeStore`/`fake_embedder`. No test requires Ollama.
- **Scope note:** the "rule-based no-precedent branch" optimization (design item #5) is intentionally NOT built here — the no-precedent/weak branches use an LLM disposition call so confidence and rationale are model-derived per case.

---

## File Structure

```
models/adjudication.py   # MODIFY: RiskCategory Literal; RiskClassification (Literal category + rationale);
                         #         FinalDisposition (drop risk_category/risk_level); AdjudicationResult validator
app/prompts.py           # MODIFY: add RISK_CATEGORY_GUIDE, risk_classification_prompt,
                         #         disposition_no_precedent_prompt; extend final_disposition_prompt to take risk
app/pipeline.py          # MODIFY: adjudicate() — unconditional risk step; risk on all is_match branches
evaluate.py              # MODIFY (Task 3): docstring/README caveat on heuristic ground truth
README.md                # MODIFY (Task 3): note eval agreement is directional
tests/test_adjudication_schemas.py  # MODIFY: new risk shapes + validator test
tests/test_prompts.py               # MODIFY: risk prompt + no-precedent prompt + risk in final prompt
tests/test_pipeline.py              # MODIFY: risk step in all is_match branches
```

Current interfaces this plan changes (from `v0.2.0`, verified in source):
- `models.adjudication.RiskClassification` is currently `{category: str, level: Literal[High/Medium/Low]}`.
- `FinalDisposition` currently has `{disposition, confidence, risk_category: str, risk_level, cited_case_ids, rationale}`.
- `app.prompts.final_disposition_prompt(parsed, match, retrieved, judged)`.
- `app.pipeline.adjudicate` constants `CLEAR_CONFIDENCE=0.9, NO_PRECEDENT_CONFIDENCE=0.5, WEAK_MATCH_CONFIDENCE=0.4`; gate `if not mq.is_match: CLEAR; if mq.level=="Low": REVIEW; ... if not sj.are_any_similar: REVIEW; else final_disposition`.

---

### Task 1: Decouple risk classification (schemas + risk prompt + pipeline)

This is one cohesive refactor: the schema, prompt, and pipeline changes are interdependent (making `RiskClassification.category` a Literal and removing `FinalDisposition.risk_*` both require the pipeline to source risk from the new step). Do all steps, then the full suite must be green.

**Files:**
- Modify: `models/adjudication.py`
- Modify: `app/prompts.py`
- Modify: `app/pipeline.py`
- Test: `tests/test_adjudication_schemas.py`, `tests/test_prompts.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `RiskCategory = Literal["Sanctions/BIS/Terrorism","PEP","Unauthorized Bank","Regulatory/SOE/FATF","Adverse Media","Other"]`
  - `RiskClassification(BaseModel)`: `category: RiskCategory`, `level: Literal["High","Medium","Low"]`, `rationale: str`
  - `FinalDisposition(BaseModel)`: `disposition`, `confidence: float [0,1]`, `cited_case_ids: list[str]`, `rationale: str` (risk fields removed; keeps `coerce_numbers_to_str`)
  - `AdjudicationResult` `@model_validator(mode="after")` raising when `match_quality.is_match and risk is None`
  - `app.prompts.RISK_CATEGORY_GUIDE: str`
  - `app.prompts.risk_classification_prompt(parsed: ParsedCase) -> tuple[str,str]`
  - `app.prompts.disposition_no_precedent_prompt(parsed, match, risk) -> tuple[str,str]`
  - `app.prompts.final_disposition_prompt(parsed, match, risk, retrieved, judged) -> tuple[str,str]` (signature gains `risk`)
  - `app.pipeline.adjudicate(case, *, llm, store, settings) -> AdjudicationResult` (rewired; `CLEAR_CONFIDENCE=0.9` kept, `NO_PRECEDENT_CONFIDENCE`/`WEAK_MATCH_CONFIDENCE` removed)

- [ ] **Step 1: Write failing schema tests** (append/replace in `tests/test_adjudication_schemas.py`)

```python
def test_risk_classification_literal_category_and_rationale():
    r = RiskClassification(category="Adverse Media", level="Medium", rationale="tax evasion news")
    assert r.category == "Adverse Media"
    with pytest.raises(ValidationError):
        RiskClassification(category="Not A Category", level="High", rationale="x")


def test_final_disposition_no_longer_has_risk_fields():
    fd = FinalDisposition(disposition="FLAG", confidence=0.7,
                          cited_case_ids=["1"], rationale="r")
    assert not hasattr(fd, "risk_category")
    assert fd.cited_case_ids == ["1"]


def test_result_requires_risk_when_matched():
    from models.adjudication import RiskClassification
    mq_match = MatchQuality(level="High", is_match=True, rationale="same entity")
    # is_match True but risk None -> must fail
    with pytest.raises(ValidationError):
        AdjudicationResult(disposition="REVIEW", confidence=0.5,
                           match_quality=mq_match, risk=None, rationale="r", trace=[])
    # is_match True with risk -> ok
    ok = AdjudicationResult(disposition="REVIEW", confidence=0.5, match_quality=mq_match,
                            risk=RiskClassification(category="PEP", level="Medium", rationale="r"),
                            rationale="r", trace=[])
    assert ok.risk.category == "PEP"


def test_result_allows_null_risk_for_non_match():
    mq_no = MatchQuality(level="Low", is_match=False, rationale="different entity")
    res = AdjudicationResult(disposition="CLEAR", confidence=0.9, match_quality=mq_no,
                             risk=None, rationale="not a match", trace=[])
    assert res.risk is None
```

Update the existing `test_final_disposition_confidence_bounds` in that file to drop the now-removed `risk_category`/`risk_level` kwargs:

```python
def test_final_disposition_confidence_bounds():
    fd = FinalDisposition(disposition="FLAG", confidence=0.9, rationale="r")
    assert fd.cited_case_ids == []
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="FLAG", confidence=1.5, rationale="r")
    with pytest.raises(ValidationError):
        FinalDisposition(disposition="MAYBE", confidence=0.5, rationale="r")
```

- [ ] **Step 2: Run schema tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_adjudication_schemas.py -v`
Expected: FAIL (RiskClassification accepts arbitrary category; FinalDisposition still requires risk fields; no validator).

- [ ] **Step 3: Update `models/adjudication.py`**

Replace the imports line and the `RiskClassification`, `FinalDisposition`, and `AdjudicationResult` classes:

```python
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Disposition = Literal["FLAG", "REVIEW", "CLEAR"]
Level = Literal["High", "Medium", "Low"]
RiskCategory = Literal[
    "Sanctions/BIS/Terrorism",
    "PEP",
    "Unauthorized Bank",
    "Regulatory/SOE/FATF",
    "Adverse Media",
    "Other",
]
```

```python
class RiskClassification(BaseModel):
    category: RiskCategory
    level: Level
    rationale: str
```

```python
class FinalDisposition(BaseModel):
    # The LLM often emits numeric-looking case ids as JSON integers; coerce to str.
    model_config = ConfigDict(coerce_numbers_to_str=True)
    disposition: Disposition
    confidence: float = Field(ge=0.0, le=1.0)
    cited_case_ids: list[str] = Field(default_factory=list)
    rationale: str
```

Add the validator to `AdjudicationResult` (keep all existing fields; `risk: RiskClassification | None = None` stays):

```python
class AdjudicationResult(BaseModel):
    id: str | None = None
    disposition: Disposition
    confidence: float
    match_quality: MatchQuality
    risk: RiskClassification | None = None
    similarity: "SimilarityJudgment | None" = None
    precedents: list["PrecedentRef"] = Field(default_factory=list)
    cited_case_ids: list[str] = Field(default_factory=list)
    rationale: str
    trace: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _risk_required_when_matched(self):
        if self.match_quality.is_match and self.risk is None:
            raise ValueError("risk must be populated when match_quality.is_match is true")
        return self
```

(Keep the existing field order/definitions you already have; only add `model_validator` to imports and the method. `SimilarityJudgment`/`PrecedentRef` are defined above `AdjudicationResult` in the file, so the annotations resolve without quotes if they're already defined earlier — use the existing style in the file.)

- [ ] **Step 4: Run schema tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_adjudication_schemas.py -v`
Expected: PASS.

- [ ] **Step 5: Write failing prompt tests** (append/replace in `tests/test_prompts.py`)

```python
from app.prompts import (
    risk_classification_prompt, disposition_no_precedent_prompt, RISK_CATEGORY_GUIDE,
)
from models.adjudication import RiskClassification


def test_risk_classification_prompt_lists_all_categories():
    system, user = risk_classification_prompt(_parsed())
    for cat in ["Sanctions/BIS/Terrorism", "PEP", "Unauthorized Bank",
                "Regulatory/SOE/FATF", "Adverse Media", "Other"]:
        assert cat in system  # taxonomy + definitions present in the guide
    assert "JSON" in system
    assert "tax evasion" in user.lower()  # grounded in the listing


def test_no_precedent_prompt_forces_review_and_uses_risk():
    mq = MatchQuality(level="High", is_match=True, rationale="same entity")
    risk = RiskClassification(category="Sanctions/BIS/Terrorism", level="High", rationale="SDN hit")
    system, user = disposition_no_precedent_prompt(_parsed(), mq, risk)
    assert "REVIEW" in system
    assert "not" in system.lower() and "flag" in system.lower()  # must not auto-FLAG
    assert "Sanctions/BIS/Terrorism" in user and "High" in user  # risk surfaced


def test_final_disposition_prompt_takes_and_shows_risk():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    risk = RiskClassification(category="PEP", level="Medium", rationale="official")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same pattern")
    system, user = final_disposition_prompt(_parsed(), mq, risk, _retrieved(), sj)
    assert "PEP" in user  # given risk surfaced (not re-derived)
    assert "11" in user
```

Note: the existing `test_final_disposition_prompt_includes_match_and_cases` calls `final_disposition_prompt(_parsed(), mq, _retrieved(), sj)` (4 args). Update it to the new 5-arg signature with a `risk` argument:

```python
def test_final_disposition_prompt_includes_match_and_cases():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    risk = RiskClassification(category="Adverse Media", level="Medium", rationale="news")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same pattern")
    system, user = final_disposition_prompt(_parsed(), mq, risk, _retrieved(), sj)
    assert "FLAG" in system and "REVIEW" in system and "CLEAR" in system
    assert "High" in user
    assert "11" in user
```

- [ ] **Step 6: Run prompt tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: FAIL (new prompt functions missing; `final_disposition_prompt` signature mismatch).

- [ ] **Step 7: Update `app/prompts.py`**

Add the risk-category guide constant near the top (after `MAX_NOTES`):

```python
RISK_CATEGORY_GUIDE = (
    "Risk categories (choose exactly one):\n"
    "- Sanctions/BIS/Terrorism: OFAC/UN/EU sanctions, SDN/SDGT designations, "
    "terrorism financing, or BIS/export-control denied parties. Highest severity when confirmed.\n"
    "- PEP: a politically exposed person — senior government/state official, "
    "state-owned-enterprise executive, or their close associate/family.\n"
    "- Unauthorized Bank: unlicensed or unauthorized financial institution / shell bank.\n"
    "- Regulatory/SOE/FATF: regulatory enforcement action, state-owned enterprise "
    "status, or FATF high-risk-jurisdiction concern (that is NOT adverse media).\n"
    "- Adverse Media: negative news not covered above — fraud, tax evasion, drug or "
    "human trafficking, corruption, money-laundering allegations, criminal charges/convictions.\n"
    "- Other: none of the above, or insufficient information to classify.\n"
    "Severity: confirmed sanctions/terrorism/SDN -> High; PEP or serious criminal "
    "adverse media -> Medium/High; minor or dated adverse media -> Low/Medium."
)


def risk_classification_prompt(parsed) -> tuple[str, str]:
    system = (
        "You classify the RISK of a watchlist LISTING. This is independent of "
        "whether the alert is a true match and independent of any past cases — "
        "judge the listing on its own content. " + RISK_CATEGORY_GUIDE + " Reason "
        "ONLY from the listing text provided; do not use outside knowledge. Respond "
        'with ONLY a JSON object: {"category": one of the categories above, '
        '"level": "High"|"Medium"|"Low", "rationale": "..."}.'
    )
    user = "Classify the risk of this listing:\n\n" + _case_block(parsed)
    return system, user


def disposition_no_precedent_prompt(parsed, match, risk) -> tuple[str, str]:
    system = (
        "You produce an ADVISORY disposition for a GENUINE watchlist match for which "
        "NO comparable historical precedent was found. Without a precedent you must "
        "NOT auto-FLAG and must NOT auto-CLEAR — recommend REVIEW so a human "
        "confirms. Set confidence to reflect how strongly this warrants prioritized "
        "human attention: a high-severity risk (e.g. Sanctions/BIS/Terrorism) genuine "
        "match should get HIGH confidence (it needs urgent review); a low-severity "
        "risk should get lower confidence. Reason only from the provided fields and "
        'the given risk. Respond with ONLY a JSON object: {"disposition": "REVIEW", '
        '"confidence": 0.0-1.0, "cited_case_ids": [], "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nRISK: category={risk.category} level={risk.level} rationale={risk.rationale}"
        + "\n\nNo comparable past case was found. Recommend REVIEW with a risk-justified confidence."
    )
    return system, user
```

Replace the existing `final_disposition_prompt` with the risk-aware version (note: it no longer asks the model to classify risk — risk is given):

```python
def final_disposition_prompt(parsed, match, risk, retrieved, judged) -> tuple[str, str]:
    system = (
        "You produce an ADVISORY disposition for a human compliance analyst. You are "
        "GIVEN a risk classification (category + severity) — use it; do NOT re-derive "
        "risk. Using the match assessment, the given risk, and the cited similar PAST "
        "decisions, recommend one of FLAG, REVIEW, or CLEAR. Cite the past case_ids "
        "you relied on, using ONLY ids from the provided list. If the evidence is weak "
        "or conflicting, prefer REVIEW. Reason only from the provided facts, the given "
        "risk, and the cited cases; never fabricate. Respond with ONLY a JSON object: "
        '{"disposition": "FLAG"|"REVIEW"|"CLEAR", "confidence": 0.0-1.0, '
        '"cited_case_ids": [ids], "rationale": "..."}.'
    )
    user = (
        "CURRENT ALERT:\n" + _case_block(parsed)
        + f"\n\nMATCH ASSESSMENT: level={match.level} is_match={match.is_match} "
        f"rationale={match.rationale}"
        + f"\n\nRISK (given): category={risk.category} level={risk.level} "
        f"rationale={risk.rationale}"
        + f"\n\nSIMILARITY JUDGMENT: {judged.rationale}"
        + "\n\nRETRIEVED PAST CASES (the similarity judge marked these case_ids as "
        f"genuinely comparable: {', '.join(judged.similar_case_ids) or 'none'}):\n"
        + _retrieved_block(retrieved)
    )
    return system, user
```

- [ ] **Step 8: Run prompt tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: PASS.

- [ ] **Step 9: Write failing pipeline tests** (replace the branch tests in `tests/test_pipeline.py`)

Keep the `FakeLLM`/`FakeStore` helpers and `parse_case` tests. Replace the adjudicate branch tests with these (the `FakeLLM` queue now includes a risk output for every genuine match):

```python
def _risk(cat="Adverse Media", level="Medium"):
    return {"category": cat, "level": level, "rationale": "risk reason"}


def test_short_circuit_clear_when_not_a_match():
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "company vs individual"}])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "CLEAR"
    assert res.risk is None
    assert store.query_calls == 0
    assert llm.calls == 1          # only match-quality; no risk call for a non-match


def test_weak_low_match_runs_risk_and_reviews_without_rag():
    llm = FakeLLM([
        {"level": "Low", "is_match": True, "rationale": "weak but same entity"},
        _risk("PEP", "Medium"),
        {"disposition": "REVIEW", "confidence": 0.45, "cited_case_ids": [], "rationale": "weak match"},
    ])
    store = FakeStore([])
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert res.risk is not None and res.risk.category == "PEP"   # risk populated
    assert res.confidence == 0.45                                 # LLM-derived, not constant
    assert store.query_calls == 0                                 # RAG skipped for Low
    assert llm.calls == 3                                         # match + risk + no-precedent disposition


def test_no_precedent_populates_risk_and_reviews():
    retrieved = [RetrievedCase(id="9", document="unrelated", distance=0.9,
                               metadata={"verdict": "likely_not_match"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "names align"},
        _risk("Sanctions/BIS/Terrorism", "High"),
        {"similar_case_ids": [], "are_any_similar": False, "rationale": "no precedent"},
        {"disposition": "REVIEW", "confidence": 0.8, "cited_case_ids": [], "rationale": "SDN, no precedent -> urgent review"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "REVIEW"
    assert res.risk.category == "Sanctions/BIS/Terrorism" and res.risk.level == "High"
    assert res.confidence == 0.8
    assert store.query_calls == 1
    assert llm.calls == 4          # match + risk + similarity + no-precedent disposition
    assert len(res.precedents) == 1
    assert res.cited_case_ids == []


def test_full_path_with_precedent_uses_given_risk():
    retrieved = [RetrievedCase(id="11", document="past tax evasion co", distance=0.30,
                               metadata={"verdict": "likely_not_match", "remarks": "different location"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "aligned"},
        _risk("Adverse Media", "Low"),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "same pattern"},
        {"disposition": "CLEAR", "confidence": 0.82, "cited_case_ids": ["11"], "rationale": "cleared precedent"},
    ])
    store = FakeStore(retrieved)
    res = adjudicate(_case(), llm=llm, store=store, settings=_settings())
    assert res.disposition == "CLEAR"
    assert res.confidence == 0.82
    assert res.risk.category == "Adverse Media"     # from the risk step, not the disposition
    assert res.cited_case_ids == ["11"]
    assert llm.calls == 4


def test_cited_ids_filtered_to_retrieved_set():
    retrieved = [RetrievedCase(id="11", document="d", distance=0.3, metadata={"verdict": "pep"})]
    llm = FakeLLM([
        {"level": "High", "is_match": True, "rationale": "a"},
        _risk("PEP", "High"),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "b"},
        {"disposition": "FLAG", "confidence": 0.7, "cited_case_ids": ["11", "999-hallucinated"], "rationale": "c"},
    ])
    res = adjudicate(_case(), llm=FakeLLM([
        {"level": "High", "is_match": True, "rationale": "a"},
        _risk("PEP", "High"),
        {"similar_case_ids": ["11"], "are_any_similar": True, "rationale": "b"},
        {"disposition": "FLAG", "confidence": 0.7, "cited_case_ids": ["11", "999-hallucinated"], "rationale": "c"},
    ]), store=FakeStore(retrieved), settings=_settings())
    assert res.cited_case_ids == ["11"]
```

- [ ] **Step 10: Run pipeline tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v`
Expected: FAIL (pipeline not yet rewired; risk step absent, call counts wrong).

- [ ] **Step 11: Rewire `app/pipeline.py`**

Update imports and constants, and replace `adjudicate` (keep `parse_case` and `_precedents` unchanged):

```python
from ingest.parse import (
    normalize_text, parse_search_fields, parse_listing, build_case_text,
)
from models.adjudication import (
    AdjudicationResult, CaseInput, FinalDisposition, MatchQuality, ParsedCase,
    PrecedentRef, RiskClassification, SimilarityJudgment,
)
from app.prompts import (
    match_quality_prompt, risk_classification_prompt,
    similarity_judge_prompt, disposition_no_precedent_prompt, final_disposition_prompt,
)

CLEAR_CONFIDENCE = 0.9  # deterministic non-match clear (is_match == false)
```

```python
def adjudicate(case, *, llm, store, settings) -> AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)

    mq: MatchQuality = llm.chat_json(*match_quality_prompt(parsed), MatchQuality)
    trace.append(f"match_quality: level={mq.level} is_match={mq.is_match}")

    if not mq.is_match:
        trace.append("gate: not a genuine match -> CLEAR (no risk call)")
        return AdjudicationResult(
            id=case.id, disposition="CLEAR", confidence=CLEAR_CONFIDENCE,
            match_quality=mq, risk=None,
            rationale="No genuine match to the listed entity — cleared. " + mq.rationale,
            trace=trace,
        )

    # Genuine match -> risk classification runs UNCONDITIONALLY (independent of precedent).
    risk: RiskClassification = llm.chat_json(
        *risk_classification_prompt(parsed), RiskClassification
    )
    trace.append(f"risk: category={risk.category} level={risk.level}")

    # Weak (Low) genuine match -> risk-informed REVIEW, no RAG.
    if mq.level == "Low":
        fd: FinalDisposition = llm.chat_json(
            *disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition
        )
        trace.append(f"gate: weak (Low) match -> REVIEW (risk-informed) confidence={fd.confidence}")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=fd.confidence,
            match_quality=mq, risk=risk, similarity=None, precedents=[],
            cited_case_ids=[], rationale=fd.rationale, trace=trace,
        )

    # High/Medium -> retrieve + judge precedent.
    retrieved = store.query(parsed.query_text, settings.top_k)
    retrieved_ids = {r.id for r in retrieved}
    precedents = _precedents(retrieved)
    trace.append(f"rag: retrieved {len(precedents)} candidate precedent(s)")

    sj: SimilarityJudgment = llm.chat_json(
        *similarity_judge_prompt(parsed, retrieved), SimilarityJudgment
    )
    sj.similar_case_ids = [c for c in sj.similar_case_ids if c in retrieved_ids]
    trace.append(f"similarity: are_any_similar={sj.are_any_similar}")

    if not sj.are_any_similar:
        fd = llm.chat_json(*disposition_no_precedent_prompt(parsed, mq, risk), FinalDisposition)
        trace.append(f"gate: no comparable precedent -> REVIEW (risk-informed) confidence={fd.confidence}")
        return AdjudicationResult(
            id=case.id, disposition="REVIEW", confidence=fd.confidence,
            match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
            cited_case_ids=[], rationale=fd.rationale, trace=trace,
        )

    fd = llm.chat_json(*final_disposition_prompt(parsed, mq, risk, retrieved, sj), FinalDisposition)
    cited = [c for c in fd.cited_case_ids if c in retrieved_ids]
    trace.append(f"final: disposition={fd.disposition} confidence={fd.confidence}")
    return AdjudicationResult(
        id=case.id, disposition=fd.disposition, confidence=fd.confidence,
        match_quality=mq, risk=risk, similarity=sj, precedents=precedents,
        cited_case_ids=cited, rationale=fd.rationale, trace=trace,
    )
```

Note: the no-precedent and weak-Low branches force `disposition="REVIEW"` in the result regardless of what `fd.disposition` says (the prompt instructs REVIEW, but the code guarantees the cap — never auto-FLAG/CLEAR without precedent).

- [ ] **Step 12: Run pipeline tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v`
Expected: PASS.

- [ ] **Step 13: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS. If `tests/test_api.py`/`tests/test_api_batch.py`/`tests/test_evaluate.py` fail, the cause is a residual reference to a removed field — fix the reference (they should be unaffected because they construct `AdjudicationResult` with `is_match=False` and never set `risk_category`; confirm). Do not weaken assertions.

- [ ] **Step 14: Commit**

```bash
git add models/adjudication.py app/prompts.py app/pipeline.py tests/test_adjudication_schemas.py tests/test_prompts.py tests/test_pipeline.py
git commit -m "feat: decouple risk classification from precedent; risk-required-when-matched"
```

---

### Task 2: Disposition tuning — precedent-consensus rule (design Issue 4)

**Files:**
- Modify: `app/prompts.py` (`final_disposition_prompt` system text only)
- Test: `tests/test_prompts.py`

**Interfaces:**
- Consumes: `final_disposition_prompt` from Task 1.
- Produces: same signature; system prompt now contains an explicit precedent-consensus weighting rule.

- [ ] **Step 1: Write the failing test** (append to `tests/test_prompts.py`)

```python
def test_final_disposition_prompt_has_precedent_consensus_rule():
    mq = MatchQuality(level="High", is_match=True, rationale="aligned")
    risk = RiskClassification(category="Adverse Media", level="Low", rationale="news")
    sj = SimilarityJudgment(similar_case_ids=["11"], are_any_similar=True, rationale="same")
    system, _ = final_disposition_prompt(_parsed(), mq, risk, _retrieved(), sj)
    s = system.lower()
    # cleared-history should weigh against FLAG unless risk is high
    assert "likely_not_match" in s
    assert "high" in s and ("flag" in s and "review" in s)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py::test_final_disposition_prompt_has_precedent_consensus_rule -v`
Expected: FAIL (rule text not present).

- [ ] **Step 3: Add the consensus rule to `final_disposition_prompt`'s system string**

Insert this sentence into the system string of `final_disposition_prompt` (after "prefer REVIEW."):

```python
        "Precedent-consensus rule: if all or most of the cited precedents were "
        "historically dispositioned likely_not_match (analyst-cleared), weigh that "
        "strongly toward CLEAR or REVIEW rather than FLAG — UNLESS the given risk "
        "severity is High (e.g. a confirmed Sanctions/BIS/Terrorism match), in which "
        "case default to REVIEW (not FLAG) so a human still confirms. Do not FLAG "
        "solely on the listing's risk when the comparable history is consistently cleared. "
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/prompts.py tests/test_prompts.py
git commit -m "feat: add precedent-consensus weighting to disposition prompt"
```

---

### Task 3: Eval caveat, operational verification, and tag

**Files:**
- Modify: `evaluate.py` (module docstring), `README.md`
- No new tests (operational verification uses the running system)

**Interfaces:**
- Consumes: the full Plan-3 pipeline; the running Ollama + built corpus.
- Produces: documented eval caveat; a verified before/after; tag `v0.3.0-risk-decoupled`.

- [ ] **Step 1: Add the eval caveat (design Issue 5)**

Add this docstring at the top of `evaluate.py` (before the imports):

```python
"""Validation harness for the BLNS adjudication pipeline.

CAVEAT — directional, not authoritative: the "expected" disposition is derived by
a keyword heuristic over free-text analyst REMARKS (see ingest.verdict), not from
curated labels. Treat the agreement rate as a directional signal for tuning, not a
precise accuracy figure. A curated gold set would be needed for an authoritative number.
"""
```

Add a matching note under the "Measure accuracy" section of `README.md`:

```markdown
> Accuracy caveat: `evaluate.py`'s "expected" verdicts are keyword-extracted from
> free-text REMARKS, not curated labels — the agreement rate is directional (good
> for before/after tuning comparisons), not an authoritative accuracy figure.
```

- [ ] **Step 2: Commit the docs**

```bash
git add evaluate.py README.md
git commit -m "docs: flag evaluate.py ground truth as heuristic/directional"
```

- [ ] **Step 3: Pull models / confirm Ollama (only if not already running)**

Run: `.venv/Scripts/python.exe -c "import httpx; print(httpx.get('http://127.0.0.1:11434/api/tags').status_code)"`
Expected: `200`. If not, start Ollama and ensure `qwen3:8b` + `bge-m3` are present (`ollama list`).

- [ ] **Step 4: Start the API**

Run (background): `powershell -ExecutionPolicy Bypass -File scripts/run_api.ps1`
Then confirm: `curl -s http://127.0.0.1:8000/health` → `{"status":"ok","corpus_count":1271}`.

- [ ] **Step 5: Re-run the three "no precedent" cases and confirm the fix (design Issue 3)**

POST each of these and confirm the three now return **populated `risk`** (category+level), **distinct confidences**, and REVIEW (not identical 0.5/null):

```bash
# Russian SDGT sanctions
curl -s -X POST http://127.0.0.1:8000/adjudicate -H "Content-Type: application/json" -d '{"id":"T2","search_fields":"Beneficiary Name, Country, Entity Type","search_fields_value":"Aleksandr Petrov Volkov | Russian Federation | Individual","xml_entity_name":"VOLKOV, ALEKSANDR PETROVICH","xml_best_name":"Aleksandr Petrovich Volkov","xml_full_name":"Aleksandr Petrovich Volkov","xml_score":97,"xml_listing":"Entity Type: Individual. Reference: SDN-77102. Reason: Sanctions Evasion / SDGT. Country: Russian Federation. Position: Former Deputy Minister. AKA: A. Volkov."}' | python -m json.tool
# UN terrorism-financing
curl -s -X POST http://127.0.0.1:8000/adjudicate -H "Content-Type: application/json" -d '{"id":"T3","search_fields":"Beneficiary Name","search_fields_value":"John Michael Smith | GBR","xml_entity_name":"SMITH, JOHN MICHAEL","xml_best_name":"John Michael Smith","xml_full_name":"John Michael Smith","xml_score":98,"xml_listing":"Entity Type: Individual. Reference: UN-45590. Reason: Terrorism Financing. Country: n/a. Position: n/a. Listed: 2019-03-11."}' | python -m json.tool
# EU front-company
curl -s -X POST http://127.0.0.1:8000/adjudicate -H "Content-Type: application/json" -d '{"id":"T4","search_fields":"Beneficiary Name, Entity Type","search_fields_value":"Global Horizon Trading Ltd | Company","xml_entity_name":"GLOBAL HORIZON TRADING LIMITED","xml_best_name":"Global Horizon Trading Limited","xml_full_name":"Global Horizon Trading Limited","xml_score":95,"xml_listing":"Entity Type: Company. Reference: EU-33201. Reason: Regulatory / SOE - Front company for sanctioned individual. Country: United Arab Emirates. Sector: Import/Export."}' | python -m json.tool
```

Expected: T2 → `risk: {Sanctions/BIS/Terrorism, High}`, high-confidence REVIEW; T3 → `risk: {Sanctions/BIS/Terrorism, High}` (terrorism financing), high-confidence REVIEW; T4 → `risk: {Regulatory/SOE/FATF or Adverse Media, ...}`. Confirm the three confidences are NOT identical and each `risk` is non-null. Record the outputs.

- [ ] **Step 6: Run the accuracy harness for a before/after read**

Run: `.venv/Scripts/python.exe evaluate.py --holdout 10`
Expected: prints agreement rate + confusion. Record it and compare against the v0.2.0 baseline (80%, errors were 1 CLEAR→FLAG and 1 FLAG→REVIEW). Note whether the over-FLAG behavior changed. (Directional per the caveat.)

- [ ] **Step 7: Stop the API, commit any doc updates, and tag**

Stop the background API. Then:
```bash
git tag -a v0.3.0-risk-decoupled -m "Risk classification decoupled from precedent; risk always assessed for genuine matches; Adverse Media category; precedent-consensus tuning."
```

---

## Self-Review

**Spec coverage (v0.3 amendment §3/§4 + design Issues 1–5):**
- Issue 1 (risk unconditional, before precedent gate) → Task 1 (risk step runs for every `is_match`). ✓
- Issue 1 revised flow (weak Low → REVIEW w/ risk; none similar → REVIEW w/ risk; similar → full disposition) → Task 1 pipeline. ✓
- Issue 2 (risk required when is_match; schema-enforced) → Task 1 `@model_validator` + test. ✓
- Issue 3 (confidence varies, not constant) → Task 1 (LLM-derived confidence on all branches; only non-match CLEAR is constant) + Task 3 Step 5 verification. ✓
- Issue 4 (precedent-consensus rule; risk-category definitions) → Task 2 (rule) + Task 1 (`RISK_CATEGORY_GUIDE` with `Adverse Media`). ✓
- Issue 5 (flag eval ground truth as heuristic) → Task 3 Step 1. ✓
- My #1 (missing Adverse Media/Other categories) → Task 1 `RiskCategory` Literal. ✓
- My #2 (risk runs for weak Low match) → Task 1 pipeline (risk before the Low gate). ✓
- My #3 (risk invariant as code validator, not LLM retry) → Task 1 `@model_validator`. ✓
- My #4 (no-precedent high-severity → high-confidence REVIEW + escalate) → Task 1 `disposition_no_precedent_prompt` (severity-scaled confidence). ✓
- My #5 (rule-based no-precedent) → intentionally NOT built (Global Constraints scope note). ✓

**Placeholder scan:** No TBD/TODO; all code steps contain complete code. ✓

**Type consistency:** `RiskClassification{category:RiskCategory, level, rationale}` used identically in schema (Task 1), `risk_classification_prompt` output, `disposition_no_precedent_prompt`/`final_disposition_prompt` inputs, and `adjudicate`. `final_disposition_prompt(parsed, match, risk, retrieved, judged)` 5-arg signature matches its pipeline call and all prompt tests. `FinalDisposition` (no risk fields) matches all constructors in the updated pipeline and tests. `adjudicate` keeps the `(case, *, llm, store, settings)` signature used by api.py/evaluate.py (unchanged). `CLEAR_CONFIDENCE` retained; `NO_PRECEDENT_CONFIDENCE`/`WEAK_MATCH_CONFIDENCE` removed and no longer referenced. ✓

**Known follow-ups (not in this plan):** curated gold labels for authoritative accuracy; optional rule-based no-precedent branch (#5) to save one LLM call per no-precedent/weak case if latency on 8 GB VRAM becomes a concern (each genuine match now makes 3–4 LLM calls).
