# Architecture

This is a condensed view. The first half describes the final design (22 Oct 2026, `POST /match/*`);
the rest documents the July–September RAG engine, whose code is still in the tree. The full engineering write-up, with the per-step prompts, gates,
cost analysis and before/after defects, is in [adjudication-pipelines.md](adjudication-pipelines.md).
The original design is in [superpowers/specs/](superpowers/specs/).

## Components

| Path | Role |
|---|---|
| `ingest/` | Reads screening exports (`.xlsx`), repairs encoding (`ftfy`), parses the semi-structured listing text, extracts the analyst verdict from free-text remarks (heuristic, optional LLM) and upserts into Chroma. |
| `rag/` | `Embedder` (Ollama `bge-m3`, batched 64 at a time), `CorpusStore` (Chroma, idempotent by case ID), and a `search` CLI. |
| `app/comparison.py` | The deterministic engine: canonical tokens, Jaro-Winkler, Soundex, OFAC-style name similarity, field alignment, points and the audit trace. |
| `app/pipeline.py`, `app/prompts.py` | The 4-call `/adjudicate` pipeline. |
| `app/pipeline_merged.py`, `app/prompts_merged.py` | The 2-call `/adjudicate/fast` pipeline. |
| `app/llm.py` | Thin Ollama client: schema-constrained JSON, Pydantic validation, retry. |
| `app/api.py`, `app/deps.py`, `app/config.py` | FastAPI app, dependency wiring, optional API key, settings (`BLNS_*` env vars). |
| `models/` | Pydantic schemas for cases, traces and results. |
| `evaluate.py`, `compare.py` | Leakage-free hold-out agreement vs historical verdicts, and an A/B harness. |
| `scripts/` | Model bring-up, run, service install/uninstall (Task Scheduler), scoped firewall rule. |
| `app/pipeline_fastv2.py` … `pipeline_fastv4_5.py`, `prompts_v3.py` … `prompts_v4_5.py` | The gate pipelines (Sep–Oct): score gate, SQLite history, policy-rated risk, team decisions first, Python-checked reasons. |
| `app/ln_parser_v2.py` | LexisNexis listing parser v2 (names × aliases × addresses × DOBs × IDs, romanisation). |
| `app/note_reasons.py`, `app/reason_checks.py`, `app/risk_sources.py`, `rag/history.py` | Analyst notes → typed reasons, Python reason checks, risk policy, SQLite history of past alerts. |
| `app/pipeline_model_test*.py`, `app/prompts_model_test*.py` | The model bake-off endpoints (`/adjudicate/modeltest/<model>`), no longer routed after 22 Oct. |
| `app/matching.py`, `app/gateway2.py`, `app/ai_review.py`, `app/groq_ai.py`, `app/wl_db.py`, `app/screened.py`, `models/wl_records.py` | The final design (22 Oct): client-format whitelist, per-client similarity search, per-record AI review with Python fact checks, local or Groq chat. |
| `experiments/` | Stand-alone parser, match-test and test-pack scripts (Sep–Oct). |
| `validation/` | Model comparisons on made-up cases (reports and prompts) and the multi-client Swagger case scripts. |
| [blns-api-bridge](https://github.com/Ark310/blns-api-bridge) (separate repo) | ASP.NET Core 8 reverse proxy for IIS/LAN, July–October. |
| `prototype/finetune/` | The first approach (LoRA fine-tuning), kept for history. |

## Final design: `POST /match/local` and `POST /match/groq` (22 Oct 2026)

```mermaid
flowchart TD
    A[Alert JSON<br/>ClientID, Screened_Fields/Values, Matched_Details] --> R{Exact repeat of a<br/>whitelisted record of this client?}
    R -- yes --> C1[CLEAR<br/>exact_repeat_whitelisted]
    R -- no --> L{Listing details<br/>available?}
    L -- no --> V1[REVIEW<br/>no_listing_details]
    L -- yes --> S{Match score<br/>comparison.py &lt; 0.80?}
    S -- yes --> C2[CLEAR<br/>score_below_threshold]
    S -- no --> G[gateway2: chunked bge-m3 similarity<br/>vs this client's whitelist, with penalties]
    G -- none >= 80 --> V2[REVIEW<br/>no_similar_whitelisted]
    G -- similar records --> AI[ai_review: one AI call per record<br/>'does the analyst's reason still hold?']
    AI --> PY[Python fact checks<br/>correct unsupported facts,<br/>downgrade unconfirmed 'applicable']
    PY --> D[CLEAR prior_adjudication_applicable ·<br/>REVIEW manual_review_required ·<br/>FLAG prior_adjudication_not_applicable]
```

The two endpoints differ only in the chat function: Ollama `gpt-oss:20b` on the machine, or a
configurable hosted LLM provider (Groq `qwen/qwen3.8-27b`, as tested; key from `BLNS_GROQ_API_KEY` / `GROQ_API_KEY`, never logged). Records
are added with `POST /whitelist/add` (one or a list; `ClientID` + `Unique_ID` identify a record).
[`examples/synthetic_whitelist.json`](../examples/synthetic_whitelist.json) and
[`examples/synthetic_alerts.json`](../examples/synthetic_alerts.json) exercise every deterministic branch.

## Gate pipelines (28 Sep – 5 Oct)

| Endpoint | Before the LLM | LLM's job | After the LLM |
|---|---|---|---|
| `fastv2` | score < 0.80 → CLEAR (REVIEW if confirmed before) | merged 2-call path | gates as `/fast` |
| `fastv3` | exact repeat; score gate; risk from `config/risk_sources.json` | same entity? same situation as a cleared case? | policy table by risk rating |
| `fastv4` – `4.2` | direct precedents (same listing / same customer) with THEN-vs-NOW table | does the precedent's reason still hold? | Python reason checks decide |
| `fastv4.3` – `4.5` | similar whitelisted hits by screened or listed name, meaning search | should we clear, citing a shown case? | CLEAR only if a cited case's reason HOLDS in Python |

## Request flow: `/adjudicate/fast` (July – September)

```mermaid
sequenceDiagram
    participant C as Caller
    participant B as .NET bridge (IIS)
    participant A as FastAPI engine (127.0.0.1)
    participant D as comparison.py
    participant O as Ollama (qwen3:8b / bge-m3)
    participant V as Chroma corpus
    C->>B: POST /adjudicate/fast (single or list)
    B->>A: forward (optional X-API-Key check)
    A->>D: build_comparison_trace(case)
    D-->>A: per-field rows + points score + blocking checks
    A->>O: embed query text (bge-m3)
    A->>V: top-k similar historical cases
    A->>O: Call A, match quality + risk (trace injected as ground truth)
    A->>O: Call B, precedent similarity + disposition (cite case IDs)
    A->>A: gates, then overwrite agreeing/differing fields from trace
    A-->>C: FLAG / REVIEW / CLEAR, rationale, cited IDs, confidence, trace
```

`/adjudicate` (4-call) runs match quality → risk → retrieval → similarity judgment →
disposition as four separate LLM calls. It's slower, but it's the longer-validated default.

## Deterministic scoring (as of `main`, 23 Sep 2026)

```text
if max(name JW, alias JW) < 0.65:  score = name score (no other field consulted)
else:                              score = name score + Σ field points
score >= 0.80  →  deterministic MATCH          (range 0.00 .. +1.53)
```

| Field | Match | Mismatch | Rule |
|---|---|---|---|
| Name / alias | + similarity (0–1) | + similarity | OFAC-style: max(whole-string JW, per-part JW anchored on the screened name). A Soundex-equal part scores 0.90. Best listed variant. |
| Entity type | 0.00 | **−0.30** | Declared type (`xml_entity_type` / listing `Entity Type:`) beats keyword inference. |
| Country | +0.05 | −0.20 (−0.25 from 28 Sep) | Alias-aware membership (US/UK/UAE/ROK/Russia/Iran/Canada + ISO). |
| Country risk (from 28 Sep) | +0.15 | 0.00 | Screened (our side) country on the high-risk third-country list. Not coverage. |
| State | +0.02 | −0.02 | Membership, then JW > 0.65. |
| City | +0.01 | −0.01 | Membership, then JW > 0.65. |
| DOB | exact +0.15 | ≤ 366 days −0.05, > 366 days −0.30 | **Only between two declared individuals**; otherwise 0.00. |
| Identification | +0.30 | 0.00 | Digits-only exact match; never penalises. |
| Street address | not scored | not scored | Reported for audit. |

The LLM receives this trace as ground truth. Its `agreeing_fields` and `differing_fields` are
replaced in code by the trace's exact/partial and mismatch rows, so "unknown" can never be
reported as a conflict.

## Safety gates (both pipelines)

- A weak or low-quality match is never auto-cleared: it goes to REVIEW.
- A genuine match with **no comparable precedent** goes to a risk-informed REVIEW.
- Risk classification is required whenever a match is genuine.
- In batch and list mode, a failing item returns REVIEW with confidence 0.0 and never fails the
  batch. Oversized batches (> 500) are rejected with 413.
- The API does **no PII logging** (access log disabled). Comparison data from `compare.py` is local only.

## Deployment (POC, July – October)

```mermaid
flowchart LR
    U[Other apps / LAN callers] -- "HTTPS + X-API-Key (required before exposure)" --> I[IIS: ASP.NET Core 8 bridge]
    I -- "http://127.0.0.1:8000" --> S[Task Scheduler service: uvicorn / FastAPI]
    S --> OL[Ollama 127.0.0.1:11434]
    S --> CH[(Chroma on disk)]
```

The bridge is in its own repo, [blns-api-bridge](https://github.com/Ark310/blns-api-bridge). In
ClearScreen it was replaced by Caddy behind Cloudflare.

- The engine ignores any configured host on purpose and always binds `127.0.0.1` when run as a
  service (`scripts/service_run.ps1`).
- On 8 GB of VRAM, set `OLLAMA_MAX_LOADED_MODELS=2` so the chat and embedding models don't evict
  each other.
