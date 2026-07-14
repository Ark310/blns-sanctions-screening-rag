# BLNS Local LLM — Plan 1: Foundations + Ingestion & RAG Corpus

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the offline foundation that turns the LexisNexis `.xlsx` exports into a clean, searchable historical-decisions corpus (Chroma) that a later adjudication pipeline can RAG over.

**Architecture:** Pure-local Python package. An ingestion CLI reads a fixed-schema `.xlsx`, repairs encoding, parses the semi-structured `XML_LISTING`, extracts a historical verdict from `REMARKS`, embeds each case with a local `bge-m3` model served by Ollama, and upserts into an on-disk Chroma collection (idempotent by row `ID`). A search CLI proves retrieval works end-to-end.

**Tech Stack:** Python 3.11, httpx (Ollama HTTP client), pydantic v2 + pydantic-settings, chromadb (on-disk), openpyxl, ftfy (encoding repair), pytest. LLM/embeddings served by Ollama (`qwen3:8b`, `bge-m3`).

## Global Constraints

- **Offline only.** No code may make outbound internet calls. The only network calls allowed are to the local Ollama server at `http://127.0.0.1:11434`.
- **No PII in logs.** Never log `SEARCH_FIELDS_VALUE`, listing text, or beneficiary names/addresses. Log counts and IDs only.
- **Python 3.11** (already installed at system level; use a project `.venv`).
- **Idempotent ingestion.** Re-running ingest on the same file must not duplicate rows (dedupe key = `ID` column).
- **All unit tests run offline** via injected fake transports/embedders — no test may require Ollama running.
- **Fixed source schema** (confirmed): columns exactly as in `Project Setup/history_export.xlsx` Sheet1 (see spec §2).
- **PII-safe git:** source `.xlsx` and `storage/` are gitignored (already configured).

---

## File Structure

```
app/
  __init__.py
  config.py          # Settings (pydantic-settings), get_settings()
  llm.py             # LLMClient: chat_text / chat_json (Ollama /api/chat)
models/
  __init__.py
  schemas.py         # pydantic models: RetrievedCase, VerdictLabel, UpsertSummary, CaseRecord
ingest/
  __init__.py
  parse.py           # normalize_text, parse_search_fields, parse_listing, build_case_text
  verdict.py         # heuristic_verdict, extract_verdict
  ingest.py          # CLI: read xlsx -> records -> store.upsert
rag/
  __init__.py
  embeddings.py      # Embedder: embed() (Ollama /api/embed)
  store.py           # CorpusStore: upsert / query / stats (Chroma)
  search.py          # CLI: python -m rag.search "query text"
scripts/
  bring_up.ps1       # install/verify Ollama, pull models
tests/
  __init__.py
  conftest.py        # shared fakes: FakeTransport, FakeEmbedder
  test_config.py
  test_parse.py
  test_llm.py
  test_embeddings.py
  test_store.py
  test_verdict.py
  test_ingest.py
data_inbox/          # drop-zone (gitignored xlsx)
storage/             # Chroma persistence (gitignored)
.env.example
requirements.txt
README.md
pytest.ini
```

---

### Task 1: Project scaffolding, dependencies, test harness

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `.env.example`, `README.md`
- Create: `app/__init__.py`, `models/__init__.py`, `ingest/__init__.py`, `rag/__init__.py`, `tests/__init__.py`, `tests/conftest.py`
- Create: `data_inbox/.gitkeep`, `storage/.gitkeep`

**Interfaces:**
- Consumes: nothing.
- Produces: importable empty packages; `tests/conftest.py` exposing `FakeTransport` and `FakeEmbedder` fixtures used by later tasks.

- [ ] **Step 1: Create the virtual environment and package dirs**

Run (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

- [ ] **Step 2: Write `requirements.txt`**

```
httpx>=0.27,<1.0
pydantic>=2.7,<3.0
pydantic-settings>=2.3,<3.0
chromadb>=0.5.5,<0.6
openpyxl>=3.1,<4.0
ftfy>=6.2,<7.0
pytest>=8.2,<9.0
```

- [ ] **Step 3: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: all install without error. Then run `pip freeze > requirements.lock.txt` to capture exact versions.

- [ ] **Step 4: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
addopts = -q
```

- [ ] **Step 5: Create empty package markers**

Create these files, each containing a single comment line `# package marker`:
`app/__init__.py`, `models/__init__.py`, `ingest/__init__.py`, `rag/__init__.py`, `tests/__init__.py`

Create `data_inbox/.gitkeep` and `storage/.gitkeep` (empty files).

- [ ] **Step 6: Write `.env.example`**

```
# Local network binding for the API (Plan 2). LAN IP or 127.0.0.1 for local-only.
BLNS_HOST=127.0.0.1
BLNS_PORT=8000
# Ollama server (local only)
BLNS_OLLAMA_BASE_URL=http://127.0.0.1:11434
BLNS_LLM_MODEL=qwen3:8b
BLNS_EMBED_MODEL=bge-m3
# Vector store
BLNS_CHROMA_DIR=storage/chroma
BLNS_COLLECTION_NAME=blns_history
BLNS_TOP_K=5
BLNS_LLM_TEMPERATURE=0.0
BLNS_LLM_MAX_RETRIES=2
# Optional API key for Plan 2 (leave blank to disable)
BLNS_API_KEY=
```

- [ ] **Step 7: Write `tests/conftest.py`**

```python
# package marker
import pytest


class FakeTransport:
    """Stand-in for the Ollama HTTP transport used by LLMClient/Embedder.

    Constructed with a list of response dicts (or a single dict); each call
    pops the next queued response. Records every payload it received.
    """

    def __init__(self, responses):
        if isinstance(responses, dict):
            responses = [responses]
        self._responses = list(responses)
        self.calls = []

    def __call__(self, payload):
        self.calls.append(payload)
        if len(self._responses) == 1:
            return self._responses[0]
        return self._responses.pop(0)


class FakeEmbedder:
    """Deterministic offline embedder: maps text length + char sum to a vector."""

    def __init__(self, dim=8):
        self.dim = dim

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            s = sum(ord(c) for c in t)
            out.append([float((s + i) % 97) / 97.0 for i in range(self.dim)])
        return out


@pytest.fixture
def fake_transport_factory():
    return FakeTransport


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
```

- [ ] **Step 8: Write `README.md` (Plan 1 section)**

```markdown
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
```

- [ ] **Step 9: Run the test harness (empty)**

Run: `pytest`
Expected: `no tests ran` (exit code 5) — confirms pytest is wired up.

- [ ] **Step 10: Commit**

```bash
git add requirements.txt requirements.lock.txt pytest.ini .env.example README.md app models ingest rag tests data_inbox storage
git commit -m "chore: scaffold BLNS project, deps, and test harness"
```

---

### Task 2: Configuration (`app/config.py`)

**Files:**
- Create: `app/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (pydantic-settings BaseSettings) with fields `host:str, port:int, ollama_base_url:str, llm_model:str, embed_model:str, chroma_dir:str, collection_name:str, top_k:int, llm_temperature:float, llm_max_retries:int, api_key:str|None`. Env prefix `BLNS_`. `get_settings() -> Settings` (lru_cached).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.ollama_base_url == "http://127.0.0.1:11434"
    assert s.llm_model == "qwen3:8b"
    assert s.embed_model == "bge-m3"
    assert s.collection_name == "blns_history"
    assert s.top_k == 5
    assert s.llm_temperature == 0.0
    assert s.api_key is None


def test_env_override(monkeypatch):
    monkeypatch.setenv("BLNS_TOP_K", "9")
    monkeypatch.setenv("BLNS_LLM_MODEL", "qwen3:14b")
    s = Settings(_env_file=None)
    assert s.top_k == 9
    assert s.llm_model == "qwen3:14b"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.config'`.

- [ ] **Step 3: Write `app/config.py`**

```python
# package marker
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BLNS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:8b"
    embed_model: str = "bge-m3"
    chroma_dir: str = "storage/chroma"
    collection_name: str = "blns_history"
    top_k: int = 5
    llm_temperature: float = 0.0
    llm_max_retries: int = 2
    api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add app/config.py tests/test_config.py
git commit -m "feat: add settings/config module"
```

---

### Task 3: Text normalization (`ingest/parse.py` part 1)

**Files:**
- Create: `ingest/parse.py`
- Test: `tests/test_parse.py`

**Interfaces:**
- Produces: `normalize_text(s: str | None) -> str` — repairs mojibake via ftfy, collapses runs of whitespace to single spaces, strips, returns `""` for `None`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_parse.py
from ingest.parse import normalize_text


def test_normalize_none_and_blank():
    assert normalize_text(None) == ""
    assert normalize_text("   ") == ""


def test_normalize_collapses_whitespace():
    assert normalize_text("Entity   Name:    Foo   Bar") == "Entity Name: Foo Bar"


def test_normalize_repairs_mojibake():
    # classic UTF-8-read-as-cp1252 artifact for "Vehículos"
    assert normalize_text("VehÃ­culos") == "Vehículos"


def test_normalize_keeps_clean_unicode():
    assert normalize_text("Baden-Württemberg") == "Baden-Württemberg"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_parse.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ingest.parse'`.

- [ ] **Step 3: Write `normalize_text` in `ingest/parse.py`**

```python
# package marker
import re

import ftfy

_WS = re.compile(r"\s+")


def normalize_text(s: str | None) -> str:
    """Repair encoding artifacts and collapse whitespace. None -> ''."""
    if not s:
        return ""
    fixed = ftfy.fix_text(str(s))
    return _WS.sub(" ", fixed).strip()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_parse.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add ingest/parse.py tests/test_parse.py
git commit -m "feat: add text normalization with encoding repair"
```

---

### Task 4: Search-fields parsing (`ingest/parse.py` part 2)

**Files:**
- Modify: `ingest/parse.py`
- Test: `tests/test_parse.py`

**Interfaces:**
- Produces: `parse_search_fields(fields: str | None, values: str | None) -> dict` — returns `{"raw": <normalized values>}` always; when the comma-count of field names equals the comma-count of values, also adds one key per field name. (Values may contain commas, e.g. addresses; when counts don't line up we keep only `raw` to avoid mis-alignment.)

- [ ] **Step 1: Write the failing test (append to `tests/test_parse.py`)**

```python
from ingest.parse import parse_search_fields


def test_parse_search_fields_aligned():
    fields = "Beneficiary Name,Beneficiary Country,Beneficiary City"
    values = "ACME CORP,COSTA RICA,SAN JOSE"
    out = parse_search_fields(fields, values)
    assert out["Beneficiary Name"] == "ACME CORP"
    assert out["Beneficiary Country"] == "COSTA RICA"
    assert out["Beneficiary City"] == "SAN JOSE"
    assert out["raw"] == "ACME CORP, COSTA RICA, SAN JOSE"


def test_parse_search_fields_misaligned_keeps_raw_only():
    # address value contains an extra comma -> counts differ -> only raw
    fields = "Name,Street Address,City"
    values = "ACME CORP,123 MAIN ST, SUITE 4,TORONTO"
    out = parse_search_fields(fields, values)
    assert out == {"raw": "ACME CORP, 123 MAIN ST, SUITE 4, TORONTO"}


def test_parse_search_fields_empty():
    assert parse_search_fields(None, None) == {"raw": ""}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_parse.py::test_parse_search_fields_aligned -v`
Expected: FAIL — `ImportError: cannot import name 'parse_search_fields'`.

- [ ] **Step 3: Add `parse_search_fields` to `ingest/parse.py`**

```python
def parse_search_fields(fields: str | None, values: str | None) -> dict:
    """Best-effort align field names to comma-joined values.

    Always returns a normalized 'raw'. Only splits into per-field keys when
    the counts match exactly, since address values can contain commas.
    """
    names = [normalize_text(f) for f in (fields or "").split(",") if f.strip()]
    raw_vals = [normalize_text(v) for v in (values or "").split(",")]
    result = {"raw": ", ".join(raw_vals) if raw_vals != [""] else ""}
    if names and len(names) == len(raw_vals):
        for name, val in zip(names, raw_vals):
            result[name] = val
    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_parse.py -v`
Expected: PASS (7 passed total).

- [ ] **Step 5: Commit**

```bash
git add ingest/parse.py tests/test_parse.py
git commit -m "feat: add best-effort search-fields parser"
```

---

### Task 5: Listing parsing + case-text builder (`ingest/parse.py` part 3)

**Files:**
- Modify: `ingest/parse.py`
- Test: `tests/test_parse.py`

**Interfaces:**
- Produces:
  - `parse_listing(raw: str | None) -> dict` with keys `raw, listed_name, reference_no, position, dob, countries(list[str]), akas(list[str]), notes`.
  - `build_case_text(search: dict, matched_names: list[str], listing: dict) -> str` — a compact single-string representation used both as the embedding text and as the human-readable document.

- [ ] **Step 1: Write the failing test (append to `tests/test_parse.py`)**

```python
from ingest.parse import parse_listing, build_case_text

SAMPLE_LISTING = (
    "Entity   Name: Transportes del Sol, S.A.   Reference No.:4200101   "
    "Reason:    Notes:According to a news report the company was raided for tax "
    "evasion.   Address Information    Country: Costa Rica   AKA Listing    "
    "AKA    Full: Transol    Additional Information    Position: Under "
    "investigation for tax evasion.  "
)


def test_parse_listing_fields():
    out = parse_listing(SAMPLE_LISTING)
    assert out["listed_name"] == "Transportes del Sol, S.A."
    assert out["reference_no"] == "4200101"
    assert "tax evasion" in out["notes"].lower()
    assert "Costa Rica" in out["countries"]
    assert "Transol" in out["akas"]
    assert "investigation" in out["position"].lower()


def test_parse_listing_empty():
    out = parse_listing(None)
    assert out["raw"] == ""
    assert out["countries"] == []
    assert out["akas"] == []


def test_build_case_text_contains_key_signals():
    search = {"raw": "ACME CORP, COSTA RICA"}
    listing = parse_listing(SAMPLE_LISTING)
    text = build_case_text(search, ["Transportes del Sol, S.A."], listing)
    assert "ACME CORP" in text
    assert "Transportes del Sol" in text
    assert "tax evasion" in text.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_parse.py::test_parse_listing_fields -v`
Expected: FAIL — `ImportError: cannot import name 'parse_listing'`.

- [ ] **Step 3: Add `parse_listing` and `build_case_text` to `ingest/parse.py`**

```python
def _grab(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text)
    return normalize_text(m.group(1)) if m else None


def parse_listing(raw: str | None) -> dict:
    """Extract structured fields from the semi-structured XML_LISTING text.

    The source uses runs of 2+ spaces as field separators.
    """
    text = raw or ""
    out: dict = {"raw": normalize_text(text)}
    out["listed_name"] = _grab(r"Name:\s*(.+?)\s{2,}", text) or _grab(r"Name:\s*(.+)", text)
    out["reference_no"] = _grab(r"Reference No\.?:\s*([0-9]+)", text)
    out["position"] = _grab(r"Position:\s*(.+?)\s{2,}", text) or _grab(r"Position:\s*(.+)", text)
    out["dob"] = _grab(r"DOB:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", text)

    countries = re.findall(r"Country:\s*([A-Za-z][A-Za-z .'-]+?)\s{2,}", text)
    out["countries"] = sorted({normalize_text(c) for c in countries if normalize_text(c)})

    akas = re.findall(r"Full:\s*(.+?)\s{2,}", text)
    out["akas"] = [normalize_text(a) for a in akas if normalize_text(a)]

    m = re.search(
        r"Notes:(.*?)(?:Address Information|AKA Listing|Additional Information|$)",
        text,
        re.DOTALL,
    )
    out["notes"] = normalize_text(m.group(1)) if m else None
    return out


def build_case_text(search: dict, matched_names: list[str], listing: dict) -> str:
    """Compact representation used as embedding text and stored document."""
    parts = []
    if search.get("raw"):
        parts.append(f"Screened party: {search['raw']}.")
    names = ", ".join(n for n in dict.fromkeys(matched_names) if n)
    if names:
        parts.append(f"Matched listed entity: {names}.")
    if listing.get("countries"):
        parts.append(f"Listing countries: {', '.join(listing['countries'])}.")
    if listing.get("position"):
        parts.append(f"Position: {listing['position']}.")
    if listing.get("notes"):
        parts.append(f"Listing notes: {listing['notes']}")
    return normalize_text(" ".join(parts))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_parse.py -v`
Expected: PASS (10 passed total).

- [ ] **Step 5: Commit**

```bash
git add ingest/parse.py tests/test_parse.py
git commit -m "feat: add XML_LISTING parser and case-text builder"
```

---

### Task 6: Pydantic schemas (`models/schemas.py`)

**Files:**
- Create: `models/schemas.py`
- Test: `tests/test_parse.py` is unaffected; add `tests/test_schemas.py`

**Interfaces:**
- Produces:
  - `VerdictLabel(BaseModel)`: `label: Literal["likely_match","likely_not_match","pep","unclear"]`, `tags: list[str] = []`.
  - `CaseRecord(BaseModel)`: `id: str`, `document: str`, `metadata: dict`.
  - `RetrievedCase(BaseModel)`: `id: str`, `document: str`, `metadata: dict`, `distance: float`.
  - `UpsertSummary(BaseModel)`: `upserted: int`, `skipped: int = 0`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schemas.py
import pytest
from pydantic import ValidationError

from models.schemas import VerdictLabel, CaseRecord, RetrievedCase, UpsertSummary


def test_verdict_label_valid():
    v = VerdictLabel(label="likely_match", tags=["pep"])
    assert v.label == "likely_match"
    assert v.tags == ["pep"]


def test_verdict_label_default_tags():
    assert VerdictLabel(label="unclear").tags == []


def test_verdict_label_rejects_bad_label():
    with pytest.raises(ValidationError):
        VerdictLabel(label="definitely")


def test_case_record_and_retrieved():
    r = CaseRecord(id="1", document="doc", metadata={"k": "v"})
    assert r.id == "1"
    rc = RetrievedCase(id="1", document="doc", metadata={}, distance=0.2)
    assert rc.distance == 0.2


def test_upsert_summary_defaults():
    assert UpsertSummary(upserted=3).skipped == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schemas.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'models.schemas'`.

- [ ] **Step 3: Write `models/schemas.py`**

```python
# package marker
from typing import Literal

from pydantic import BaseModel, Field


class VerdictLabel(BaseModel):
    label: Literal["likely_match", "likely_not_match", "pep", "unclear"]
    tags: list[str] = Field(default_factory=list)


class CaseRecord(BaseModel):
    id: str
    document: str
    metadata: dict


class RetrievedCase(BaseModel):
    id: str
    document: str
    metadata: dict
    distance: float


class UpsertSummary(BaseModel):
    upserted: int
    skipped: int = 0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_schemas.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add models/schemas.py tests/test_schemas.py
git commit -m "feat: add pydantic schemas for ingestion/RAG"
```

---

### Task 7: LLM client (`app/llm.py`)

**Files:**
- Create: `app/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `FakeTransport` from conftest; `VerdictLabel` from `models.schemas`.
- Produces: `LLMClient(base_url:str, model:str, temperature:float=0.0, max_retries:int=2, transport=None, timeout:float=120.0)` with:
  - `chat_text(system:str, user:str, fmt:str|None=None) -> str`
  - `chat_json(system:str, user:str, schema:type[BaseModel]) -> BaseModel` (validates, retries up to `max_retries`, raises `LLMError` on final failure).
  - `LLMError(RuntimeError)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_llm.py
import json

import pytest

from app.llm import LLMClient, LLMError
from models.schemas import VerdictLabel
from tests.conftest import FakeTransport


def _chat_response(content: str) -> dict:
    return {"message": {"content": content}}


def test_chat_text_sends_payload_and_returns_content():
    t = FakeTransport(_chat_response("hello"))
    c = LLMClient("http://x", "qwen3:8b", transport=t)
    out = c.chat_text("sys", "usr")
    assert out == "hello"
    assert t.calls[0]["model"] == "qwen3:8b"
    assert t.calls[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert t.calls[0]["options"]["temperature"] == 0.0


def test_chat_json_parses_valid():
    payload = json.dumps({"label": "likely_match", "tags": ["pep"]})
    t = FakeTransport(_chat_response(payload))
    c = LLMClient("http://x", "m", transport=t)
    out = c.chat_json("sys", "usr", VerdictLabel)
    assert isinstance(out, VerdictLabel)
    assert out.label == "likely_match"


def test_chat_json_retries_then_succeeds():
    bad = _chat_response("not json")
    good = _chat_response(json.dumps({"label": "unclear"}))
    t = FakeTransport([bad, good])
    c = LLMClient("http://x", "m", max_retries=2, transport=t)
    out = c.chat_json("sys", "usr", VerdictLabel)
    assert out.label == "unclear"
    assert len(t.calls) == 2


def test_chat_json_raises_after_exhausting_retries():
    t = FakeTransport([_chat_response("nope"), _chat_response("still nope"), _chat_response("bad")])
    c = LLMClient("http://x", "m", max_retries=2, transport=t)
    with pytest.raises(LLMError):
        c.chat_json("sys", "usr", VerdictLabel)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_llm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.llm'`.

- [ ] **Step 3: Write `app/llm.py`**

```python
# package marker
import json

import httpx
from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    pass


class LLMClient:
    """Thin client over Ollama's /api/chat with JSON-validated helpers."""

    def __init__(self, base_url, model, temperature=0.0, max_retries=2,
                 transport=None, timeout=120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._transport = transport  # callable(payload) -> dict (for tests)
        self.timeout = timeout

    def _post(self, path, payload):
        if self._transport is not None:
            return self._transport(payload)
        resp = httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def chat_text(self, system, user, fmt=None):
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": self.temperature},
        }
        if fmt is not None:
            payload["format"] = fmt
        data = self._post("/api/chat", payload)
        return data["message"]["content"]

    def chat_json(self, system, user, schema: type[BaseModel]):
        last_err = None
        user_aug = user
        for _ in range(self.max_retries + 1):
            content = self.chat_text(system, user_aug, fmt="json")
            try:
                return schema.model_validate(json.loads(content))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                user_aug = (
                    user
                    + "\n\nYour previous reply was invalid. Respond with ONLY a "
                    "valid JSON object matching the required schema."
                )
        raise LLMError(f"No valid JSON after {self.max_retries + 1} attempts: {last_err}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_llm.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add app/llm.py tests/test_llm.py
git commit -m "feat: add Ollama LLM client with JSON validation + retry"
```

---

### Task 8: Embeddings client (`rag/embeddings.py`)

**Files:**
- Create: `rag/embeddings.py`
- Test: `tests/test_embeddings.py`

**Interfaces:**
- Consumes: `FakeTransport`.
- Produces: `Embedder(base_url:str, model:str, transport=None, timeout:float=120.0)` with `embed(texts: str | list[str]) -> list[list[float]]` (calls Ollama `/api/embed`; single string is wrapped to a one-element batch).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_embeddings.py
from rag.embeddings import Embedder
from tests.conftest import FakeTransport


def test_embed_batch():
    t = FakeTransport({"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    e = Embedder("http://x", "bge-m3", transport=t)
    out = e.embed(["a", "b"])
    assert out == [[0.1, 0.2], [0.3, 0.4]]
    assert t.calls[0]["model"] == "bge-m3"
    assert t.calls[0]["input"] == ["a", "b"]


def test_embed_single_string_wrapped():
    t = FakeTransport({"embeddings": [[0.5, 0.6]]})
    e = Embedder("http://x", "bge-m3", transport=t)
    out = e.embed("hello")
    assert out == [[0.5, 0.6]]
    assert t.calls[0]["input"] == ["hello"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_embeddings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rag.embeddings'`.

- [ ] **Step 3: Write `rag/embeddings.py`**

```python
# package marker
import httpx


class Embedder:
    """Local embeddings via Ollama /api/embed."""

    def __init__(self, base_url, model, transport=None, timeout=120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._transport = transport
        self.timeout = timeout

    def _post(self, path, payload):
        if self._transport is not None:
            return self._transport(payload)
        resp = httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        data = self._post("/api/embed", {"model": self.model, "input": texts})
        return data["embeddings"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_embeddings.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add rag/embeddings.py tests/test_embeddings.py
git commit -m "feat: add Ollama embeddings client"
```

---

### Task 9: Corpus store (`rag/store.py`)

**Files:**
- Create: `rag/store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: `FakeEmbedder`; `CaseRecord`, `RetrievedCase`, `UpsertSummary` from `models.schemas`.
- Produces: `CorpusStore(chroma_dir:str, collection_name:str, embedder)` with:
  - `upsert(records: list[CaseRecord]) -> UpsertSummary`
  - `query(text:str, k:int, where:dict|None=None) -> list[RetrievedCase]`
  - `stats() -> dict` (`{"count": int, "collection": str}`).
  - Idempotency: upserting the same `id` twice does not increase count.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_store.py
from models.schemas import CaseRecord
from rag.store import CorpusStore


def _store(tmp_path, embedder):
    return CorpusStore(str(tmp_path / "chroma"), "test_coll", embedder)


def test_upsert_and_count(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    recs = [
        CaseRecord(id="1", document="tax evasion company costa rica", metadata={"verdict": "likely_not_match"}),
        CaseRecord(id="2", document="pep arts institute germany", metadata={"verdict": "likely_match"}),
    ]
    summary = s.upsert(recs)
    assert summary.upserted == 2
    assert s.stats()["count"] == 2


def test_upsert_is_idempotent(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    rec = CaseRecord(id="1", document="same doc", metadata={})
    s.upsert([rec])
    s.upsert([rec])
    assert s.stats()["count"] == 1


def test_query_returns_records(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    s.upsert([
        CaseRecord(id="1", document="tax evasion costa rica", metadata={"verdict": "likely_not_match"}),
        CaseRecord(id="2", document="pep germany", metadata={"verdict": "likely_match"}),
    ])
    results = s.query("tax evasion costa rica", k=2)
    assert len(results) == 2
    ids = {r.id for r in results}
    assert ids == {"1", "2"}
    assert all(isinstance(r.distance, float) for r in results)


def test_upsert_empty(tmp_path, fake_embedder):
    s = _store(tmp_path, fake_embedder)
    assert s.upsert([]).upserted == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_store.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rag.store'`.

- [ ] **Step 3: Write `rag/store.py`**

```python
# package marker
import chromadb

from models.schemas import CaseRecord, RetrievedCase, UpsertSummary


class CorpusStore:
    """On-disk Chroma collection with externally-computed embeddings."""

    def __init__(self, chroma_dir, collection_name, embedder):
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder

    def upsert(self, records: list[CaseRecord]) -> UpsertSummary:
        if not records:
            return UpsertSummary(upserted=0)
        embeddings = self.embedder.embed([r.document for r in records])
        self.collection.upsert(
            ids=[r.id for r in records],
            embeddings=embeddings,
            documents=[r.document for r in records],
            metadatas=[r.metadata or {} for r in records],
        )
        return UpsertSummary(upserted=len(records))

    def query(self, text, k, where=None) -> list[RetrievedCase]:
        emb = self.embedder.embed([text])[0]
        res = self.collection.query(
            query_embeddings=[emb], n_results=k, where=where
        )
        out: list[RetrievedCase] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for i in range(len(ids)):
            out.append(
                RetrievedCase(
                    id=ids[i],
                    document=docs[i],
                    metadata=metas[i] or {},
                    distance=float(dists[i]),
                )
            )
        return out

    def stats(self) -> dict:
        return {"count": self.collection.count(), "collection": self.collection.name}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_store.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add rag/store.py tests/test_store.py
git commit -m "feat: add Chroma corpus store (upsert/query/stats)"
```

---

### Task 10: Verdict extraction (`ingest/verdict.py`)

**Files:**
- Create: `ingest/verdict.py`
- Test: `tests/test_verdict.py`

**Interfaces:**
- Consumes: `VerdictLabel` from `models.schemas`; optional `LLMClient`.
- Produces:
  - `heuristic_verdict(remarks: str | None) -> VerdictLabel` — deterministic, offline. Checks negative patterns before positive to avoid the "not a positive match" trap.
  - `extract_verdict(remarks: str | None, llm=None) -> VerdictLabel` — uses `llm.chat_json` with `VERDICT_SYSTEM`/`VERDICT_USER` prompts when `llm` is provided; falls back to `heuristic_verdict` when `llm` is `None` or the LLM call raises.
  - `VERDICT_SYSTEM: str`, `verdict_user_prompt(remarks:str) -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_verdict.py
import json

from ingest.verdict import heuristic_verdict, extract_verdict
from models.schemas import VerdictLabel
from tests.conftest import FakeTransport
from app.llm import LLMClient


def test_heuristic_negative():
    v = heuristic_verdict("WITHOUT PREJUDICE IT IS LIKELY NOT A MATCH, DIFFERENT LOCATION")
    assert v.label == "likely_not_match"
    assert "different location" in v.tags


def test_heuristic_not_a_positive_match_is_negative():
    v = heuristic_verdict("DOES NOT APPEAR TO BE A POSITIVE MATCH AS THE BENE IS A BUSINESS")
    assert v.label == "likely_not_match"


def test_heuristic_positive_with_threshold_tag():
    v = heuristic_verdict("LIKELY THIS IS A POSITIVE MATCH. ONLY 1 DEAL, WELL BELOW THE THRESHOLD")
    assert v.label == "likely_match"
    assert "below threshold" in v.tags


def test_heuristic_unclear():
    assert heuristic_verdict("see attached").label == "unclear"


def test_extract_verdict_falls_back_without_llm():
    v = extract_verdict("LIKELY NOT A MATCH")
    assert v.label == "likely_not_match"


def test_extract_verdict_uses_llm():
    resp = {"message": {"content": json.dumps({"label": "pep", "tags": ["soe"]})}}
    llm = LLMClient("http://x", "m", transport=FakeTransport(resp))
    v = extract_verdict("SOE LINKED TO TELECOM SECTOR", llm=llm)
    assert v.label == "pep"


def test_extract_verdict_llm_error_falls_back():
    # transport returns malformed content on every attempt -> LLMError -> heuristic
    bad = {"message": {"content": "garbage"}}
    llm = LLMClient("http://x", "m", max_retries=1, transport=FakeTransport([bad, bad]))
    v = extract_verdict("LIKELY NOT A MATCH, DIFFERENT NAME", llm=llm)
    assert v.label == "likely_not_match"
    assert "different name" in v.tags
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_verdict.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ingest.verdict'`.

- [ ] **Step 3: Write `ingest/verdict.py`**

```python
# package marker
from app.llm import LLMError
from models.schemas import VerdictLabel

_NEGATIVE = [
    "not a match",
    "does not appear to be",
    "not a positive match",
    "no match",
    "unlikely",
]
_POSITIVE = [
    "positive match",
    "is a match",
    "appears to be a match",
    "confirmed match",
    "true match",
]


def _tags(text: str) -> list[str]:
    tags = []
    if "different location" in text or "different address" in text:
        tags.append("different location")
    if "different name" in text:
        tags.append("different name")
    if "below the threshold" in text or "below threshold" in text or "less than 100k" in text:
        tags.append("below threshold")
    if "pep" in text:
        tags.append("pep")
    if "soe" in text or "state owned" in text or "state-owned" in text:
        tags.append("soe")
    if "adverse media" in text:
        tags.append("adverse media")
    return tags


def heuristic_verdict(remarks: str | None) -> VerdictLabel:
    text = (remarks or "").lower()
    tags = _tags(text)
    if any(p in text for p in _NEGATIVE):
        label = "likely_not_match"
    elif any(p in text for p in _POSITIVE):
        label = "likely_match"
    elif "pep" in text:
        label = "pep"
    else:
        label = "unclear"
    return VerdictLabel(label=label, tags=tags)


VERDICT_SYSTEM = (
    "You classify a compliance analyst's disposition note about a watchlist "
    "alert. Decide the analyst's conclusion. Respond with ONLY a JSON object: "
    '{"label": one of "likely_match"|"likely_not_match"|"pep"|"unclear", '
    '"tags": array of short lowercase reason strings}. Base your answer only on '
    "the note; do not invent facts."
)


def verdict_user_prompt(remarks: str) -> str:
    return f"Analyst note:\n\"\"\"\n{remarks}\n\"\"\"\n\nClassify it."


def extract_verdict(remarks: str | None, llm=None) -> VerdictLabel:
    if llm is None:
        return heuristic_verdict(remarks)
    try:
        return llm.chat_json(VERDICT_SYSTEM, verdict_user_prompt(remarks or ""), VerdictLabel)
    except LLMError:
        return heuristic_verdict(remarks)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_verdict.py -v`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add ingest/verdict.py tests/test_verdict.py
git commit -m "feat: add verdict extraction (heuristic + optional LLM)"
```

---

### Task 11: Ingestion orchestrator (`ingest/ingest.py`)

**Files:**
- Create: `ingest/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `normalize_text, parse_search_fields, parse_listing, build_case_text` (parse), `extract_verdict` (verdict), `CorpusStore` (store), `CaseRecord` (schemas).
- Produces:
  - `HEADERS: list[str]` — expected column order.
  - `load_rows(path: str) -> list[dict]` — reads Sheet1 into a list of dicts keyed by header; skips fully-empty rows.
  - `row_to_record(row: dict, llm=None) -> CaseRecord` — builds the embedding document + metadata (`id, verdict, tags, listed_name, countries, reference_no`), stores `remarks` in metadata.
  - `ingest_file(path: str, store, llm=None) -> UpsertSummary`.
  - `main()` — argparse CLI: `--path` (file or dir, default `data_inbox`), `--use-llm` flag (builds an `LLMClient` from settings for verdict labeling).
- Metadata values are Chroma-safe (str/int/float/bool only): `tags` and `countries` are stored as comma-joined strings.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ingest.py
import openpyxl

from ingest.ingest import HEADERS, load_rows, row_to_record, ingest_file
from rag.store import CorpusStore


def _make_xlsx(path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(HEADERS)
    ws.append([
        5100101, 510202, 5100303,
        "Beneficiary Name,Beneficiary Country,Beneficiary City",
        "ACME CORP,COSTA RICA,SAN JOSE",
        "Transportes del Sol, S.A.", 99, "Transportes del Sol, S.A.",
        "Transportes del Sol, S.A.", 98,
        "WorldCompliance", "2/24/2026",
        "Entity   Name: Transportes del Sol, S.A.   Reference No.:4200101   "
        "Notes:raided for tax evasion.   Country: Costa Rica   ",
        "ADVERSE MEDIA, LIKELY NOT A MATCH, DIFFERENT LOCATION",
    ])
    ws.append([None] * len(HEADERS))  # empty row must be skipped
    wb.save(path)


def test_load_rows_skips_empty(tmp_path):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p)
    rows = load_rows(str(p))
    assert len(rows) == 1
    assert rows[0]["ID"] == 5100101


def test_row_to_record_builds_document_and_metadata(tmp_path):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p)
    row = load_rows(str(p))[0]
    rec = row_to_record(row)
    assert rec.id == "5100101"
    assert "Transportes del Sol" in rec.document
    assert "tax evasion" in rec.document.lower()
    assert rec.metadata["verdict"] == "likely_not_match"
    assert "different location" in rec.metadata["tags"]
    assert rec.metadata["reference_no"] == "4200101"
    assert "LIKELY NOT A MATCH" in rec.metadata["remarks"]


def test_ingest_file_populates_store(tmp_path, fake_embedder):
    p = tmp_path / "s.xlsx"
    _make_xlsx(p)
    store = CorpusStore(str(tmp_path / "chroma"), "c", fake_embedder)
    summary = ingest_file(str(p), store)
    assert summary.upserted == 1
    assert store.stats()["count"] == 1
    hits = store.query("tax evasion costa rica", k=1)
    assert hits[0].metadata["verdict"] == "likely_not_match"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ingest.ingest'`.

- [ ] **Step 3: Write `ingest/ingest.py`**

```python
# package marker
import argparse
import glob
import os

import openpyxl

from app.config import get_settings
from app.llm import LLMClient
from ingest.parse import (
    normalize_text,
    parse_search_fields,
    parse_listing,
    build_case_text,
)
from ingest.verdict import extract_verdict
from models.schemas import CaseRecord, UpsertSummary
from rag.embeddings import Embedder
from rag.store import CorpusStore

HEADERS = [
    "ID", "BLNS_BATCH_ID", "BLNS_TRANS_ID", "SEARCH_FIELDS", "SEARCH_FIELDS_VALUE",
    "XML_ENTITY_NAME", "XML_ENTITY_SCORE", "XML_BEST_NAME", "XML_FULL_NAME",
    "XML_SCORE", "XML_FILE_NAME", "XML_FILE_DATE", "XML_LISTING", "REMARKS",
]


def load_rows(path: str) -> list[dict]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb["Sheet1"] if "Sheet1" in wb.sheetnames else wb.worksheets[0]
    rows_iter = ws.iter_rows(values_only=True)
    header = next(rows_iter)
    header = [h for h in header if h is not None]
    out: list[dict] = []
    for values in rows_iter:
        cells = list(values)[: len(header)]
        if all(c is None or str(c).strip() == "" for c in cells):
            continue
        out.append({header[i]: cells[i] if i < len(cells) else None for i in range(len(header))})
    wb.close()
    return out


def row_to_record(row: dict, llm=None) -> CaseRecord:
    search = parse_search_fields(row.get("SEARCH_FIELDS"), row.get("SEARCH_FIELDS_VALUE"))
    matched = [
        normalize_text(row.get("XML_ENTITY_NAME")),
        normalize_text(row.get("XML_BEST_NAME")),
        normalize_text(row.get("XML_FULL_NAME")),
    ]
    listing = parse_listing(row.get("XML_LISTING"))
    remarks = normalize_text(row.get("REMARKS"))
    verdict = extract_verdict(remarks, llm=llm)
    document = build_case_text(search, matched, listing)

    metadata = {
        "verdict": verdict.label,
        "tags": ", ".join(verdict.tags),
        "listed_name": listing.get("listed_name") or "",
        "countries": ", ".join(listing.get("countries") or []),
        "reference_no": listing.get("reference_no") or "",
        "remarks": remarks,
    }
    return CaseRecord(id=str(row.get("ID")), document=document, metadata=metadata)


def ingest_file(path: str, store, llm=None) -> UpsertSummary:
    rows = load_rows(path)
    records = [row_to_record(r, llm=llm) for r in rows if r.get("ID") is not None]
    summary = store.upsert(records)
    print(f"[ingest] {os.path.basename(path)}: {summary.upserted} records upserted")
    return summary


def _resolve_paths(path: str) -> list[str]:
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.xlsx")))
    return [path]


def main():
    parser = argparse.ArgumentParser(description="Ingest LexisNexis xlsx into the corpus.")
    parser.add_argument("--path", default="data_inbox", help="xlsx file or directory")
    parser.add_argument("--use-llm", action="store_true", help="use LLM for verdict labeling")
    args = parser.parse_args()

    settings = get_settings()
    embedder = Embedder(settings.ollama_base_url, settings.embed_model)
    store = CorpusStore(settings.chroma_dir, settings.collection_name, embedder)
    llm = None
    if args.use_llm:
        llm = LLMClient(
            settings.ollama_base_url, settings.llm_model,
            temperature=settings.llm_temperature, max_retries=settings.llm_max_retries,
        )

    files = _resolve_paths(args.path)
    if not files:
        print(f"[ingest] no .xlsx files found at {args.path}")
        return
    total = 0
    for f in files:
        total += ingest_file(f, store, llm=llm).upserted
    print(f"[ingest] done. total upserted: {total}. corpus size: {store.stats()['count']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Run the full unit suite**

Run: `pytest`
Expected: PASS (all tests from Tasks 2–11 green; ~30 tests).

- [ ] **Step 6: Commit**

```bash
git add ingest/ingest.py tests/test_ingest.py
git commit -m "feat: add ingestion orchestrator CLI"
```

---

### Task 12: Search CLI, model bring-up, and first real corpus build

**Files:**
- Create: `rag/search.py`, `scripts/bring_up.ps1`
- Modify: `README.md` (verify run steps)

**Interfaces:**
- Consumes: `get_settings`, `Embedder`, `CorpusStore`.
- Produces: `python -m rag.search "<query>"` prints top-k retrieved cases (id, verdict, distance, short document snippet). **No PII beyond what's already in the corpus is printed to logs; snippet is truncated.**

- [ ] **Step 1: Write `rag/search.py`**

```python
# package marker
import argparse

from app.config import get_settings
from rag.embeddings import Embedder
from rag.store import CorpusStore


def main():
    parser = argparse.ArgumentParser(description="Search the historical corpus.")
    parser.add_argument("query", help="free-text query")
    parser.add_argument("-k", type=int, default=None, help="top-k (default from settings)")
    args = parser.parse_args()

    settings = get_settings()
    embedder = Embedder(settings.ollama_base_url, settings.embed_model)
    store = CorpusStore(settings.chroma_dir, settings.collection_name, embedder)
    k = args.k or settings.top_k

    results = store.query(args.query, k=k)
    print(f"Corpus size: {store.stats()['count']}. Top {len(results)} for query:\n")
    for r in results:
        snippet = (r.document[:160] + "…") if len(r.document) > 160 else r.document
        print(f"  id={r.id}  verdict={r.metadata.get('verdict')}  dist={r.distance:.4f}")
        print(f"    {snippet}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write `scripts/bring_up.ps1`**

```powershell
# Installs/verifies Ollama and pulls the required local models.
# Offline-first: only Ollama's model registry is contacted, over the local
# machine's internet connection, during this one-time setup.
Write-Host "== BLNS model bring-up =="

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Host "Ollama not found. Install it with:"
    Write-Host "  winget install Ollama.Ollama"
    Write-Host "Then re-run this script."
    exit 1
}

Write-Host "Ollama found: $((ollama --version))"
Write-Host "Pulling LLM model qwen3:8b (this downloads several GB the first time)..."
ollama pull qwen3:8b
Write-Host "Pulling embedding model bge-m3..."
ollama pull bge-m3
Write-Host "Verifying models are available:"
ollama list
Write-Host "Done. Ollama serves at http://127.0.0.1:11434"
```

- [ ] **Step 3: Run bring-up (one-time, requires internet for the model download only)**

Run: `powershell -ExecutionPolicy Bypass -File scripts/bring_up.ps1`
Expected: `ollama list` shows both `qwen3:8b` and `bge-m3`. If Ollama isn't installed, follow the printed `winget` instruction, then re-run.

- [ ] **Step 4: Verify Ollama embeddings respond**

Run:
```bash
curl -s http://127.0.0.1:11434/api/embed -d '{"model":"bge-m3","input":["test"]}' | head -c 120
```
Expected: JSON beginning `{"model":"bge-m3","embeddings":[[` — confirms the embedder is live.

- [ ] **Step 5: Copy the source data into the inbox and build the real corpus**

Run (PowerShell):
```powershell
copy ".\Project Setup\history_export.xlsx" ".\data_inbox\"
python -m ingest.ingest --path data_inbox
```
Expected: prints `total upserted: 1274` (or the exact non-empty row count) and `corpus size: 1274`.

- [ ] **Step 6: Sanity-check retrieval on the real corpus**

Run:
```bash
python -m rag.search "company under investigation for tax evasion different location"
```
Expected: returns top-k rows; the top hit(s) should be tax-evasion/adverse-media cases with sensible `verdict` labels. Eyeball that the retrieved cases are topically relevant.

- [ ] **Step 7: Commit and tag the milestone**

```bash
git add rag/search.py scripts/bring_up.ps1 README.md
git commit -m "feat: add corpus search CLI and model bring-up script"
git tag v0.1.0-corpus
```

Note: `storage/` and `data_inbox/*.xlsx` are gitignored — the built corpus and source data are NOT committed (PII-safe).

---

## Self-Review

**Spec coverage (Plan 1 portion of spec §§2,4,5,6):**
- §2 data model & fixed schema → Task 11 (`HEADERS`, `load_rows`). ✓
- §2 encoding repair → Task 3 (`normalize_text` + ftfy). ✓
- §2 PII never logged / never committed → Global Constraints + Task 12 note + gitignore. ✓
- §4 anti-hallucination — grounding foundations (structured fields, schema-validated LLM output, retry) → Tasks 5, 7, 10. (Match/similarity/disposition gates are Plan 2.) ✓
- §5 stack (Ollama, bge-m3, Chroma, pydantic) → Tasks 7, 8, 9, 2. ✓
- §6 `data_inbox/`, `ingest.py`, listing parse, verdict extraction, idempotent upsert, summary → Tasks 9, 10, 11. ✓
- Multilingual embeddings (bge-m3) → Task 8 + bring-up Task 12. ✓
- Search/debug retrieval (spec §7 `/search` foundation) → Task 12. ✓

**Deferred to Plan 2 (intentionally, not gaps):** adjudication pipeline, match-quality/similarity/disposition prompts, FastAPI + Swagger, LAN firewall lockdown, `evaluate.py`. These are noted in the spec and will be a second plan.

**Placeholder scan:** No TBD/TODO; every code step contains complete code. ✓

**Type consistency:** `VerdictLabel`, `CaseRecord`, `RetrievedCase`, `UpsertSummary` used identically across Tasks 6–12. `Embedder.embed`, `CorpusStore.upsert/query/stats`, `LLMClient.chat_json/chat_text` signatures match their consumers. Metadata stored as Chroma-safe strings (tags/countries joined) — consistent between Task 11 producer and Task 9 store. ✓
