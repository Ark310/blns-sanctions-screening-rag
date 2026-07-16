# BLNS Local LLM Alert Adjudication — Design Spec

- **Date:** 2026-07-14
- **Version:** 0.1 (design)
- **Author:** Abdul Khatri
- **Status:** Approved for planning

---

## 1. Purpose

Build a **local, offline** LLM system that assists analysts in adjudicating
watchlist / sanctions screening alerts (BLNS). When LexisNexis (WorldCompliance)
returns a potential match between an incoming payment party (beneficiary) and a
listed entity, the system produces an **advisory recommendation** —
`FLAG` / `REVIEW` / `CLEAR` — with reasoning, cited historical precedents, and a
confidence score. A human analyst makes the final call.

The system runs entirely on this machine and is reachable **only on the local
network**, never the internet. No data leaves the box.

### Why the previous attempt failed

The prior build let the model decide everything from scratch and hallucinated.
This design keeps the LLM as the reasoning engine (per requirements the LLM does
the matching) but wraps it in strict grounding: structured field presentation,
schema-constrained output, mandatory citation of retrieved precedents, and
abstention to human REVIEW when evidence is weak.

---

## 2. Domain & Data

Source: `Project Setup/history_export.xlsx`, Sheet1 — **1,274 historically adjudicated
cases** (Sheet2/Sheet3 empty). Fixed column layout (confirmed will not change):

| Column | Meaning |
|---|---|
| `ID` | Unique row id (dedupe key) |
| `BLNS_BATCH_ID`, `BLNS_TRANS_ID` | Batch / transaction identifiers |
| `SEARCH_FIELDS` | Which input fields were screened (e.g. Beneficiary Name, Address, Country, City) |
| `SEARCH_FIELDS_VALUE` | The incoming party values (the entity being screened) |
| `XML_ENTITY_NAME`, `XML_BEST_NAME`, `XML_FULL_NAME` | The matched listed entity's names |
| `XML_ENTITY_SCORE`, `XML_SCORE` | Vendor match scores (signal only — mostly 98–100 even for non-matches) |
| `XML_FILE_NAME`, `XML_FILE_DATE` | Source list file + date |
| `XML_LISTING` | Full free-text detail on the listed entity (reason, notes, address, AKAs, position) |
| `REMARKS` | **The analyst's historical disposition + reasoning** — the RAG gold |

**Key insight:** the vendor score is not the discriminator (non-matches also
score 98–100). The real signal is field consistency (name, entity type
person vs company, country, city, address) plus context in the listing. The
`REMARKS` column is the historical-decisions corpus the RAG layer retrieves from.

**Data quality note:** the xlsx contains encoding artifacts (e.g. `Veh�culos`);
ingestion must repair encoding before storage.

**PII:** `SEARCH_FIELDS_VALUE` and listing text contain counterparty names and
addresses. Per org data policy, this data (a) never leaves the machine, (b) is
never written to logs, and (c) is not reproduced in documentation. The local-only
architecture enforces this by construction.

---

## 3. Adjudication Pipeline

> **Amended 2026-07-15 (v0.3 design).** The original pipeline (kept in git history
> and shipped as v0.2.0-adjudication) gated **risk classification** behind precedent
> availability — it ran only on the "similar precedent found" branch. Live testing
> proved the flaw: genuine matches with no precedent (Russian SDGT sanctions, UN
> terrorism-financing, EU front-company) all returned an identical `REVIEW /
> confidence 0.5 / risk: null` because no risk step ever ran. Risk is a property of
> the *listing itself* and is independent of whether we've seen a similar case
> before. The revised flow below decouples it.

```
LexisNexis case ──► POST /adjudicate
  1. Data prep (code)   : repair encoding, parse fields, lay out
                          beneficiary vs matched-entity cleanly for the model
  2. MATCH QUALITY (LLM): High / Medium / Low + is_match + fields agree/differ + rationale
       ├─ not a match (is_match=false) ─────► FINAL DISPOSITION = CLEAR  (short-circuit, no risk call)
       └─ genuine match (is_match=true, ANY level) ─►
             3. RISK CLASSIFICATION (LLM, UNCONDITIONAL): category + severity level
                (runs for every genuine match — High, Medium AND weak Low — from the
                 listing's own fields; does NOT depend on precedent)
             ├─ weak match (level = Low)  ─────────────► FINAL DISPOSITION = REVIEW
             │        (risk-informed; no RAG; no cited ids; confidence varies by severity)
             └─ High / Medium ─► 4. RAG RETRIEVE (code): top-k similar past cases from Chroma
                                 5. SIMILARITY JUDGE (LLM): are any retrieved cases truly similar?
                                      ├─ none similar ──► FINAL DISPOSITION = REVIEW
                                      │      (risk-informed; forced REVIEW cap; no cited ids;
                                      │       high severity → HIGH-confidence REVIEW + escalate note)
                                      └─ similar found ─► 6. FINAL DISPOSITION (LLM):
                                             uses risk output + cited precedents; can reach
                                             FLAG/REVIEW/CLEAR + confidence + rationale.
                                             Precedent-consensus rule: if all/most cited
                                             precedents are likely_not_match → lean CLEAR/REVIEW
                                             over FLAG, UNLESS risk severity is High → REVIEW
                                             (never auto-FLAG on cleared history alone).
```

**Risk taxonomy (required output of step 3), each with severity High/Medium/Low:**
`Sanctions/BIS/Terrorism`, `PEP`, `Unauthorized Bank`, `Regulatory/SOE/FATF`,
**`Adverse Media`** (negative news: fraud, tax evasion, trafficking, etc. — a large
share of the corpus that previously had no bucket and was mislabeled), `Other`.
The prompt gives a one-line definition + example per category.

Mapping to the original workflow image: step 2 = *Match Quality*; step 3 = *Risk
Classification* (now its own stage, as the image always intended); steps 4–5 =
*Historical Decisions*; the terminal = *Final Disposition* (FLAG / REVIEW / CLEAR).

### Decision authority
Advisory. The system recommends; a human confirms. Confidence-driven abstention:
weak evidence or no precedent → recommend **REVIEW** rather than a confident
FLAG/CLEAR. A genuine match with no precedent is **never auto-FLAGged and never
auto-CLEARed** — it is a risk-informed REVIEW (severity drives confidence and
triage priority).

### Invariants (schema-enforced)
- `risk` (category + level) MUST be populated whenever `match_quality.is_match ==
  true`, regardless of which downstream branch runs. Enforced by a pydantic
  model-validator on the result + tests (a code invariant, not an LLM retry).
- `confidence` is derived per-case from the risk + disposition reasoning — never a
  hardcoded constant. Two different listings must not yield identical confidence by
  construction.
- Non-matches (`is_match == false`) carry `risk = null` (correctly — nothing to
  score).

---

## 4. Anti-Hallucination Strategy

Since the LLM (not code) makes the match call, grounding is enforced around it:

1. **Structured field presentation** — code cleans and lays out the actual field
   values so the model reasons over facts, not recollection.
2. **Short-circuit gate (non-matches only)** — a *non-match* (`is_match=false`)
   returns CLEAR without a risk call (nothing to score). This does NOT extend to
   genuine-but-precedent-less matches: any genuine match (`is_match=true`) always
   runs risk classification (see §3). Risk is grounded in the listing's own fields,
   so there is no hallucination surface — the earlier design wrongly skipped it.
3. **RAG is grounding, not decoration** — the model sees *actual* retrieved
   `REMARKS` with their `ID`s and must **cite the case IDs** it relied on.
4. **Similarity judge gate** — the LLM must confirm retrieved cases are genuinely
   similar; "no comparable precedent" is a valid, expected answer (no invention).
5. **Schema-constrained output** — every LLM step returns JSON validated by
   pydantic; invalid output triggers a bounded retry. No free-form rambling.
6. **Abstain over guess** — low confidence → REVIEW.
7. **Low temperature**, no outside-knowledge claims; reasoning limited to provided
   fields + retrieved cases.

---

## 5. Components & Stack

All local, no internet. Python 3.11 (already installed).

| Component | Choice | Rationale |
|---|---|---|
| LLM runtime | **Ollama**, serving **Qwen3-8B (Q4_K_M)** | Strong reasoning + thinking mode; fits 8 GB VRAM on GPU; cleanest local runtime on Windows; isolates old broken models |
| Embeddings | **bge-m3** (local) | Listings are multilingual (Spanish/German); English-only embeddings would miss matches |
| Vector store | **Chroma** (on-disk, embedded) | No server to administer; metadata filtering; pure-local |
| API | **FastAPI + uvicorn** | Swagger UI for free at `/docs` |
| Schemas | **pydantic** | Enforces structured LLM output |
| Excel | **openpyxl / pandas** | Read fixed-schema xlsx |

**Hardware target (verified):** AMD Ryzen 7 7700 (8c/16t), 31 GB RAM,
RTX 5060 Ti **8 GB VRAM**, 532 GB free, Windows Server 2019. Qwen3-8B Q4 fits on
GPU with headroom for context.

---

## 6. Ingestion & RAG Corpus

- **`data_inbox/`** — drop `.xlsx` files (fixed layout).
- **`ingest.py`**:
  1. Read sheet; **repair encoding**.
  2. Parse `XML_LISTING` into structured fields (listed name, reference no.,
     reason/notes, address, AKAs, position).
  3. **Extract historical verdict** from `REMARKS` (LLM + heuristic labeling pass →
     `likely_match` / `likely_not_match` / `pep` / tags such as
     "different location", "below threshold", "entity-type mismatch").
  4. Embed (bge-m3) and **upsert into Chroma, idempotent by `ID`**.
  5. Print an ingestion summary (added / skipped / updated).
- Re-runnable; each new file grows the historical corpus.

---

## 7. API & Local-Network Lockdown

**Endpoints:**
- `POST /adjudicate` — single case (primary Swagger testing path).
- `POST /adjudicate/batch` — upload a sheet; returns all results for review.
- `GET /health` — liveness + model/corpus status.
- `GET /corpus/stats` — corpus size, last ingest.
- `GET /search` — debug: show what RAG retrieves for a query.

**Lockdown:**
- uvicorn binds to the machine's LAN IP (configurable via `.env`).
- **Windows Firewall inbound rule scoped to `LocalSubnet`** (setup script) —
  reachable on the LAN, blocked from the internet.
- Optional `X-API-Key` header (defense-in-depth).
- **No outbound internet calls anywhere in the system.**

---

## 8. Validation Harness

- **`evaluate.py`** — holds out a slice of the 1,274 cases, runs them through the
  pipeline, compares recommended disposition vs. the analyst's historical verdict
  (from ingestion). Outputs an accuracy report: agreement rate, disagreement
  breakdown, confidence calibration. This is how the approach is judged with
  numbers before committing further.

---

## 9. Project Layout & Versioning

```
Local BLNS LLM Project/
  app/            API (FastAPI) + adjudication pipeline
  ingest/         ingest.py + XML_LISTING/REMARKS parsers
  rag/            embeddings + Chroma retrieval
  models/         pydantic schemas + LLM prompt templates
  scripts/        firewall setup, model pull, env setup
  data_inbox/     drop-zone for new .xlsx
  storage/        Chroma persistence (gitignored)
  docs/           specs, README
  .env            host/IP, model names, top-k, thresholds
  requirements.txt (pinned)
  README.md
```

- Git-versioned (repo initialized). Semantic versioning; tag `v0.1.0` at first
  working end-to-end run.
- `.gitignore` excludes `storage/`, `.env`, source data with PII, and model files.

---

## 10. Out of Scope (for now)

- Autonomous decisioning (system stays advisory).
- Heavy production stack (vLLM/Qdrant/microservices) — design does not preclude a
  later upgrade.
- Multi-user auth beyond the optional API key.
- Ingesting non-xlsx or variable-schema sources.

---

## 11. Success Criteria

1. End-to-end: a LexisNexis case in → structured advisory recommendation out, via
   Swagger.
2. Clear non-matches short-circuit to CLEAR without spurious risk reasoning.
3. Genuine matches retrieve and **cite** real historical precedents; no invented
   citations.
4. `evaluate.py` produces a measurable agreement rate against historical verdicts.
5. API reachable on LAN only; no internet exposure; no PII in logs.
6. Clean, isolated setup — old models cannot interfere.
