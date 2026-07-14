# BLNS Local LLM — Alert Adjudication

Local, offline assistant for adjudicating LexisNexis watchlist alerts.
See `docs/superpowers/specs/2026-07-14-blns-local-llm-adjudication-design.md`.

## Setup
1. `python -m venv .venv && .\.venv\Scripts\Activate.ps1`
2. `pip install -r requirements.txt`
3. Install Ollama + models: `powershell scripts/bring_up.ps1`
4. `copy .env.example .env` and adjust if needed.

## Build the historical corpus
1. Drop LexisNexis `.xlsx` exports into `data_inbox/`.
2. `python -m ingest.ingest --path data_inbox`
3. Search it: `python -m rag.search "company under investigation for tax evasion"`
