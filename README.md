# BLNS: Sanctions Screening Alert Adjudication (R&D)

> The research and development behind a screening-alert adjudication product: four months of
> measured experiments in deciding **BlackList Name Screening (BLNS)** alerts as **CLEAR / REVIEW /
> FLAG**, from a fine-tuned local model, to grounded RAG on an 8 GB GPU, to deterministic gates, to a
> whitelist-driven AI review that Python fact-checks.

> **This RAG R&D became ClearScreen, its production-ready version →
> [clearscreen](https://github.com/Ark310/clearscreen)**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Swagger-009688?logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen3%20%7C%20gpt--oss%20%7C%20bge--m3-000000)
![Groq](https://img.shields.io/badge/Groq-qwen3.8--27b-F55036)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-FF6F00)
![SQLite](https://img.shields.io/badge/SQLite-history%20%2B%20whitelist-003B57?logo=sqlite&logoColor=white)
![Tests](https://img.shields.io/badge/tests-727%20pytest-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)
![Built with Claude Code](https://img.shields.io/badge/Built%20with-Claude%20Code-D97757?logo=anthropic&logoColor=white)

---

<!-- showcase:banner:start -->
> 🧭 Part of **Abdul Raqeeb Khatri's portfolio**: [📂 Hub](https://github.com/Ark310/portfolio) · [🌐 Site](https://portfolio.khatris.ca) · [💼 Experience](https://github.com/Ark310/experience)
<!-- showcase:banner:end -->

## Overview

Payment and onboarding systems screen every party against sanctions, PEP and adverse-media lists. A
commercial screening engine (here **LexisNexis WorldCompliance**) returns *potential matches*, and most
are false positives: a shared surname, a same-named company in another country, a bank matched to its
own subsidiary. Each still has to be cleared by a compliance analyst, who writes down why. Often it is
the same reason as last time.

This repo is the R&D (a proof of concept) that set out to take that load off analysts **without ever clearing a
real match**. It ran on one Windows machine with an 8 GB GPU and went through four designs, each kept in
the history and measured against the one before:

| Phase | Dates | Design | Outcome |
|---|---|---|---|
| 1 | 6–14 Jul | Fine-tune a small local model on 134,952 labelled decisions (`prototype/finetune/`) | Loss 1.80 → 0.13, but it parroted boilerplate and could not cite precedent. Dropped. |
| 2 | 14 Jul – 23 Sep | Grounded RAG: deterministic comparison trace + LLM over 1,271 past analyst decisions (Ollama, Chroma), tags v0.1.0 – v0.6.0 | 72–80% directional agreement; OFAC-style name scoring 48/50 on a constructed set |
| 3 | 24 Sep – 5 Oct | **Gate pipelines** `fastv2` … `fastv4.5`: Python clears what it can; the LLM only judges whether a past analyst reason still holds; a model bake-off | 0.27 s per row; **84%** leave-one-out agreement; 108/111 on a 37-alert pack |
| 4 | 6–26 Oct | Local vs hosted LLMs on made-up cases, then a **client-format whitelist** with a per-record AI review that Python fact-checks (`/match/local`, `/match/groq`) | The model became configurable (local, or a hosted LLM provider: Groq, as tested); this design became the product |

The core rule that survived every iteration: **an alert is auto-cleared only when it is an exact repeat,
when the deterministic match score says it is clearly not the listed party, or when an earlier analyst's
reason demonstrably still holds, with the AI's reading checked fact by fact in Python.** Everything
uncertain goes to a human.

> **Status:** research code, superseded by ClearScreen. Accuracy figures come from small or
> heuristic-labelled sets and are directional. No real screening data is included (see
> [Data and privacy](#data-and-privacy)).

<!-- showcase:why-impact:start -->
## 💡 Why I Built It

Screening engines return mostly false-positive name matches, and every one still has to be adjudicated by a compliance analyst. The data is confidential, so the first design kept everything on one machine, and every later change had to prove itself with measured tests.

## 📈 Impact

- Turns a manual queue into an advisory pipeline that recommends FLAG, REVIEW or CLEAR with cited precedents from about 1,271 historical analyst decisions. The analyst always decides.
- The original pipeline runs entirely on one Windows machine with an 8 GB consumer GPU, with no cloud calls.
- Safety gates make sure a weak match is never auto-cleared and a failure on one alert never sinks a batch.
- Pivoted from a QLoRA fine-tune that hallucinated audit claims to a grounded RAG + deterministic-scoring design, which scored 48/50 on the constructed evaluation set.
- Three more months of measured iterations after the RAG pivot (0.27 s/row deterministic gates, 84% leave-one-out agreement, a 6-model bake-off) became [ClearScreen](https://github.com/Ark310/clearscreen), its production-ready version.

`48/50 on eval set` · `0.27 s/row gates` · `727 tests` · `→ ClearScreen`
<!-- showcase:why-impact:end -->

## Features

- **Deterministic scoring engine** (`app/comparison.py`): OFAC-style name similarity (whole-string vs
  per-part Jaro-Winkler, Soundex credit for transliterations), a 0.65 evaluation floor and 0.80 match
  threshold, field points for entity type, country (and high-risk country), state, city, DOB and IDs, and
  a full audit trace.
- **LexisNexis listing parser** (`app/ln_parser_v2.py`): splits a raw listing into name × alias ×
  address × DOB × ID rows, romanises Chinese, Korean, Arabic and Devanagari names, scores every row.
- **Final flow** (`app/matching.py`, 22 Oct): exact repeat → CLEAR; no listing details → REVIEW;
  score < 0.80 → CLEAR; no similar whitelisted record of *this client* → REVIEW; otherwise an AI review
  per similar record, with Python correcting unsupported facts and downgrading unconfirmed answers.
- **Per-client whitelist** in the client's own format (`POST /whitelist/add`, `excel_to_whitelist.py`),
  every lookup scoped to one `ClientID`; chunked `bge-m3` similarity with explicit penalties
  (`app/gateway2.py`).
- **Configurable model**: `POST /match/local` (Ollama gpt-oss 20B) and `POST /match/groq` (a
  configurable hosted LLM provider: Groq qwen3.8-27b, as tested) differ only in the chat function.
- **Earlier pipelines kept in code**: the 4-call `/adjudicate` RAG pipeline, the 2-call `/fast`
  path, the `fastv2` … `fastv4.5` gate pipelines and the model-test pipelines, with their unit tests.
- **Evaluation tooling**: leakage-free hold-out evaluation, an A/B harness, model-comparison scripts on
  made-up cases (`validate_ai.py`, `validation/`), and the stand-alone parser / match-test / test-pack
  scripts in [`experiments/`](experiments/).
- **Windows deployment scripts**: model bring-up, a localhost-only Task Scheduler service, a scoped
  firewall rule. The LAN front door was a separate .NET project:
  **[blns-api-bridge](https://github.com/Ark310/blns-api-bridge)**.

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn, Swagger UI, Pydantic v2 / pydantic-settings |
| Matching | Pure-Python Jaro-Winkler and Soundex, rapidfuzz, pycountry, python-dateutil |
| LLMs | Ollama: qwen3:8b (Jul–Sep), gpt-oss:20b, plus qwen3:4b / 30b-a3b, deepseek-r1:8b in the bake-off; a configurable hosted LLM provider (Groq qwen3.8-27b, as tested; Oct) |
| Embeddings | `bge-m3` via Ollama (CPU for per-alert work, GPU for bulk) |
| Stores | ChromaDB 0.5 (RAG corpus), SQLite (`history.db` of past alerts, `whitelist.db`) |
| Ingestion | openpyxl, ftfy |
| Ops | PowerShell scripts, Windows Task Scheduler, IIS (.NET bridge) |
| Tests | pytest, 727 test cases (561 test functions); LLMs and embeddings are faked |
| Prototype | Transformers + PEFT (LoRA/QLoRA), bitsandbytes, llama.cpp GGUF |

## Architecture

The final design (22 Oct 2026):

```mermaid
flowchart LR
    W[Client's whitelisted alerts<br/>+ analyst reasons] -->|POST /whitelist/add| DB[(whitelist.db<br/>per ClientID<br/>+ chunk embeddings)]
    A[New alert<br/>ClientID + screened values<br/>+ LexisNexis listing] --> R{exact repeat?}
    R -- yes --> C1[CLEAR]
    R -- no --> S{match score<br/>&lt; 0.80?}
    S -- yes --> C2[CLEAR]
    S -- no --> G[similar whitelisted records<br/>of this client]
    DB --> G
    G -- none --> V[REVIEW]
    G -- similar --> AI[AI review per record<br/>local gpt-oss or hosted provider]
    AI --> P[Python fact checks]
    P --> D[CLEAR / REVIEW / FLAG<br/>+ precedent + reason]
```

The July–September RAG engine, the gate pipelines and the scoring table are described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); the full engineering write-up of the RAG pipelines is in
[docs/adjudication-pipelines.md](docs/adjudication-pipelines.md).

## Getting Started

> Case data is personal data. Never commit exports, the `storage/` databases or API output.

```powershell
git clone https://github.com/Ark310/blns-sanctions-screening-rag.git
cd blns-sanctions-screening-rag
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy config.example.env .env               # placeholders and loopback defaults
ollama pull bge-m3; ollama pull gpt-oss:20b  # for /match/local; /match/groq needs BLNS_GROQ_API_KEY
powershell scripts/run_api.ps1             # http://127.0.0.1:8000/docs
```

Load the fictional whitelist and send the fictional alerts:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/whitelist/add -H "Content-Type: application/json" --data "@examples/synthetic_whitelist.json"
curl.exe -s -X POST http://127.0.0.1:8000/match/local   -H "Content-Type: application/json" --data "@examples/synthetic_alerts.json"
```

Checked with the test fakes (no model needed for the first four branches):

| Alert | Expected | Why |
|---|---|---|
| A-1001 | CLEAR `exact_repeat_whitelisted` | identical to client A's record WL-1 |
| A-1002 | CLEAR `score_below_threshold` | a different person (score 0.48) |
| A-1003 | CLEAR `score_below_threshold` | same name, but Canada vs the listing's China (score 0.74) |
| B-2001 | REVIEW `no_similar_whitelisted` | strong match (1.04); client B has no similar whitelisted record, and client A's is never used |
| A-1004 | REVIEW or FLAG, never CLEAR | the customer is now in the listed city, so the analyst's "different location" reason no longer holds; Python overrules an AI "applicable" |

The older endpoints (`/adjudicate`, `/adjudicate/fast`, `fastv2` … `fastv4.5`, model tests) were
unrouted on 22 Oct. To run them, check out the last commit before the snapshot
(`git log --grep "pattern-gpt-oss-20b" -1`) and use [`examples/synthetic_cases.json`](examples/synthetic_cases.json)
with `/adjudicate/fast`; the RAG corpus is built with `python -m ingest.ingest --path data_inbox` from your
own labelled export.

**Tests** need no GPU, Ollama or Groq:

```powershell
python -m pytest          # 727 tests
```

## Configuration

All settings are `BLNS_*` environment variables (see [`config.example.env`](config.example.env)): host and
port (the service script always binds `127.0.0.1`), Ollama URL and models, Chroma and SQLite paths,
an optional API key (`BLNS_API_KEY`, required on the `/whitelist` and `/match` routes when set), and
`BLNS_GROQ_API_KEY` (or `GROQ_API_KEY`) for `/match/groq`. Keys are never logged or returned.

## Evaluation highlights

All aggregates, from the author's local runs. Labels are analysts' historical decisions (directional)
or reviewer judgement on constructed cases.

| When | Test | Result |
|---|---|---|
| 15–22 Jul | RAG `/adjudicate` vs `/fast` | 80% vs 75% on 20 hold-outs (42.2 s vs 11.5 s); 56% vs 72% on 100 cases |
| 23 Sep | OFAC-style names + entity penalty, deterministic stage | 48/50 on 50 constructed cases, 0 missed matches |
| 26 Sep | 601-row match test, Python only | **0.57 ms per row** |
| 28 Sep | same 50 rows: `/fast` → `fastv2` → `fastv3` | 30.0 s → 7.0 s → **0.27 s per row** |
| 29 Sep | `fastv4` leave-one-out history test, 50 past alerts | **42/50 (84%)** agreement with the analyst |
| 2 Oct | model bake-off (fastv4.4 prompt, 2 alerts × 3 runs) | gpt-oss 20B with a modified prompt 6/6 at ~27 s; qwen3:8b 6/6 at ~60 s; others 3–5/6 |
| 2 Oct | `fast5v2-gpt-oss-20b-low`, 37 alerts × 3 runs | 108/111, 2.9 s per AI call |
| 14 Oct | made-up hard cases: local gpt-oss 20B vs Groq gpt-oss-120b vs **Groq qwen3.8-27b** | qwen 5/5 after Python's checks and 3/3 on the complicated case; no false clears by any model. **Best in the tests: Groq qwen.** |
| 20–21 Oct | 26 hits through the full flow vs 19,992 whitelisted records | 26/26 for local and Groq, 0 false clears, 21 decided by Python alone; 19.8 s vs 3.9 s per AI call |

## Project Journey

The full, sourced story is in **[docs/JOURNEY.md](docs/JOURNEY.md)**. In short:

1. **Fine-tune (6–14 Jul).** Learned the format, not the judgement. Case-specific facts belong in
   retrieval, not weights.
2. **Grounded RAG (14 Jul – 10 Aug).** Plans 1–6 (tags v0.1.0 – v0.6.0), a localhost service behind a
   [.NET bridge](https://github.com/Ark310/blns-api-bridge), and the discovery that the model invented
   agreeing fields, fixed by a deterministic trace that overwrites them.
3. **Deterministic scoring (16–23 Sep).** Jaro-Winkler points, then OFAC-style name matching.
4. **Gate pipelines (24 Sep – 1 Oct).** A real listing parser; Python clears what it can; the team's past
   decisions become the evidence; an AI CLEAR must cite a case whose reason Python confirms.
5. **Model choice (2–21 Oct).** Six local models, then local vs hosted models on made-up data. In those
   tests Groq qwen was the most accurate and about five times faster per call, so the model call became
   configurable: local, or a hosted LLM provider (Groq, as tested).
6. **Fresh start (22–26 Oct).** Client-format whitelist, per-client isolation, one AI call per precedent.
   On 4 Nov the code moved into **ClearScreen**, the parser byte-for-byte and the scoring engine with only
   its imports changed.

**What didn't work:** fine-tuning on 8 GB; letting the LLM classify risk; a 20-case prompt that silently
overflowed a 4,096-token window; a small local model clearing "customer now in Burma" until Python, not the
prompt, owned contradictions; and an IIS bridge with an optional key, replaced in the product by Caddy,
Cloudflare and mandatory per-client keys.

## Data and privacy

- No screening data, analyst notes, history or whitelist databases, run outputs or result reports are
  included. `storage/`, `validation/hits/` and the client case files stay on the build machine.
- Names, companies, addresses, dates of birth and alert or reference numbers in tests, scripts and docs
  are fictional replacements. Replacements were applied consistently, so the tests still compare like
  with like and pass as they did on the original.
- Hosted models were only ever tested with invented parties.

## 🤖 Built with AI

Built with **Claude Code** as pair programmer, using a spec → plan → subagent-driven workflow (the plans
are in `docs/superpowers/`), plus dedicated security-review sessions on the September scoring changes.

| Metric | Value |
|---|---|
| Commits | 165: 141 engine commits from the original git history (26 of them merges of feature branches), 13 prototype snapshots, 4 experiment snapshots, 6 snapshots of the uncommitted October work, 1 portfolio commit |
| Original commits with an explicit Claude co-author trailer | 106 of 141 (the portfolio build adds the trailer to every commit by convention) |
| Claude Code sessions | 7 transcripts for 30 Jul – 24 Sep on the build machine; earlier July sessions survive only as saved notes; later sessions were not exported |
| Tests | 727 pytest cases: 715 pass in a light venv; the 12 that need a real ChromaDB were not run there. Same result as the unmodified original. |
| Date span | 7 Jul 2026 → 26 Oct 2026 |

Designed and built by Abdul Raqeeb Khatri, with Claude Code and Codex as AI pair-programmers.

*History note:* the prototype, the experiments and the October rework were never committed on the build
machine. Their commits are reconstructed from file modification times and say so in their messages.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Abdul Raqeeb Khatri.

<!-- showcase:footer:start -->
---

<p align="center"><a href="https://github.com/Ark310/portfolio">← Back to the portfolio hub</a> · <a href="https://portfolio.khatris.ca">Interactive site</a> · <a href="https://github.com/Ark310/experience">Experience</a></p>

**Related projects:** [ClearScreen (pseudonym)](https://github.com/Ark310/clearscreen) · [BLNS API Bridge](https://github.com/Ark310/blns-api-bridge) · [Local LLM Setup](https://github.com/Ark310/local-llm-setup)
<!-- showcase:footer:end -->
