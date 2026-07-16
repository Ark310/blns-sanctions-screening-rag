# BLNS Local LLM — Alert Adjudication

Local, offline assistant for adjudicating LexisNexis watchlist alerts.
See `docs/superpowers/specs/2026-07-14-blns-local-llm-adjudication-design.md`.

## Setup
1. `python -m venv .venv && .\.venv\Scripts\Activate.ps1`
2. `pip install -r requirements.txt`
3. Install Ollama + models: `powershell -ExecutionPolicy Bypass -File scripts/bring_up.ps1`
4. `copy .env.example .env` and adjust if needed.

## Build the historical corpus
1. Drop LexisNexis `.xlsx` exports into `data_inbox/`.
2. `python -m ingest.ingest --path data_inbox`
3. Search it: `python -m rag.search "company under investigation for tax evasion"`
   (output includes counterparty/listing text and is PII — do not redirect it into shared or committed logs)

`storage/` (the built Chroma corpus) and `data_inbox/*.xlsx` (source data) are
gitignored — never committed, since both may contain PII.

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

> Accuracy caveat: `evaluate.py`'s "expected" verdicts are keyword-extracted from
> free-text REMARKS, not curated labels — the agreement rate is directional (good
> for before/after tuning comparisons), not an authoritative accuracy figure.

> Note: `GET /search` and adjudication responses include counterparty/listing
> text (PII). Do not redirect API output into shared or committed logs.
