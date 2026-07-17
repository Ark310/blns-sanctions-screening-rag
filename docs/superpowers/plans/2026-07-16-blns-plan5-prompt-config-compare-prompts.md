# BLNS Local LLM — Plan 5: File-based hybrid prompt defaults + compare `--prompts`

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** (Option 2) Let the hybrid endpoint load its per-step prompt *defaults* from an editable `config/hybrid_prompts.json` file, and (Option 1) let `compare.py --prompts <file>` send a tuned prompt set to the hybrid endpoint in auto mode — so both "hybrid with tuned defaults" and "A vs hybrid+tuned" are testable.

**Architecture:** One shared prompt-config JSON (the `PromptOverrides` shape: the 5 step keys, each optional). Resolution precedence per step becomes **request override > config file > built-in code default**. This is additive: no request and no config file → identical to today's behavior.

**Tech Stack:** Unchanged. Builds on `plan4-hybrid-endpoint`.

## Global Constraints

- **Additive / non-breaking.** With no config file present and no `--prompts`, behavior is exactly as Plan 4. The A path (`/adjudicate`) is untouched.
- **Guardrails intact.** Config-file/`--prompts` instructions are still only the *instruction* text; code still appends the JSON contract + risk-category enum + data/blocking, and the forced-REVIEW caps still hold. A config value can no more break the pipeline than a request override can.
- **Config file is not PII.** `config/hybrid_prompts.json` holds prompt instructions (no case data). The live file is gitignored (per-deployment tuning); a committed `.example` documents the format.
- **Offline; all unit tests via fakes / tmp files.** No test requires Ollama.
- **Shared format:** the prompt config JSON keys are a subset of `{match_quality, risk_classification, similarity_judge, no_precedent_disposition, final_disposition}`, each a string. Unknown keys ignored; missing keys fall through to code defaults.

## File Structure

```
app/config.py            # MODIFY: add hybrid_prompts_file setting
app/prompt_config.py     # NEW: load_hybrid_prompt_config(path) -> dict
app/pipeline_hybrid.py   # MODIFY: resolve instruction = request-override > config-file > default
compare.py               # MODIFY: --prompts <file> ; load_prompts() ; send in auto mode
config/hybrid_prompts.example.json  # NEW: documented example (committed)
.gitignore               # MODIFY: ignore config/hybrid_prompts.json (live), keep .example
tests/test_prompt_config.py     # NEW
tests/test_pipeline_hybrid.py   # MODIFY: config-file tier tests
tests/test_compare.py           # MODIFY: load_prompts test
```

Reused interfaces (verified): `app.pipeline_hybrid.adjudicate_hybrid(case, overrides, *, llm, store, settings)`; `PromptOverrides` fields; the `*_h` prompt fns take `instruction=None`; `app.config.Settings` (pydantic-settings, env prefix `BLNS_`).

---

### Task 1: Config loader + settings (`app/prompt_config.py`)

**Files:**
- Create: `app/prompt_config.py`
- Modify: `app/config.py` (add setting)
- Test: `tests/test_prompt_config.py`

**Interfaces:**
- Produces:
  - `Settings.hybrid_prompts_file: str = "config/hybrid_prompts.json"` (env `BLNS_HYBRID_PROMPTS_FILE`).
  - `app.prompt_config.VALID_STEPS: tuple[str,...]` = the 5 step names.
  - `load_hybrid_prompt_config(path: str | None) -> dict` — returns `{}` if `path` is falsy or the file is missing/empty/invalid JSON; otherwise a dict keeping only string values for keys in `VALID_STEPS`. Never raises on a bad file (logs nothing — returns `{}`), so a malformed config can't take the endpoint down.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_prompt_config.py
import json

from app.prompt_config import load_hybrid_prompt_config, VALID_STEPS


def test_missing_or_empty_path_returns_empty():
    assert load_hybrid_prompt_config(None) == {}
    assert load_hybrid_prompt_config("") == {}
    assert load_hybrid_prompt_config("does/not/exist.json") == {}


def test_loads_valid_keys_only(tmp_path):
    p = tmp_path / "hp.json"
    p.write_text(json.dumps({
        "match_quality": "custom match",
        "final_disposition": "custom final",
        "bogus_key": "ignored",
        "risk_classification": 123,   # non-string ignored
    }), encoding="utf-8")
    cfg = load_hybrid_prompt_config(str(p))
    assert cfg == {"match_quality": "custom match", "final_disposition": "custom final"}
    assert set(cfg).issubset(set(VALID_STEPS))


def test_malformed_json_returns_empty(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{ not valid json", encoding="utf-8")
    assert load_hybrid_prompt_config(str(p)) == {}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompt_config.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Add the setting to `app/config.py`**

Add this field to the `Settings` class (alongside the others, before `api_key`):

```python
    hybrid_prompts_file: str = "config/hybrid_prompts.json"
```

- [ ] **Step 4: Write `app/prompt_config.py`**

```python
import json
import os

VALID_STEPS = (
    "match_quality",
    "risk_classification",
    "similarity_judge",
    "no_precedent_disposition",
    "final_disposition",
)


def load_hybrid_prompt_config(path: str | None) -> dict:
    """Load per-step prompt instruction defaults from a JSON file.

    Returns {} when the path is falsy, the file is missing, or the content is
    invalid — never raises, so a bad config file cannot take the endpoint down.
    Only string values for known steps are kept.
    """
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in VALID_STEPS and isinstance(v, str)}
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompt_config.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add app/prompt_config.py app/config.py tests/test_prompt_config.py
git commit -m "feat: add hybrid prompt-config loader + setting"
```

---

### Task 2: Wire config-file tier into the hybrid pipeline (`app/pipeline_hybrid.py`)

**Files:**
- Modify: `app/pipeline_hybrid.py`
- Test: `tests/test_pipeline_hybrid.py`

**Interfaces:**
- Consumes: `load_hybrid_prompt_config`; `settings.hybrid_prompts_file`.
- Behavior change: for each step, the instruction passed to the `*_h` prompt becomes `getattr(overrides, step) or config.get(step)` (request override wins; else config-file value; else `None` → the `*_h` code default). No signature change to `adjudicate_hybrid`.

- [ ] **Step 1: Write the failing tests (append to `tests/test_pipeline_hybrid.py`)**

```python
import json as _json


def _settings_with_config(tmp_path, cfg: dict):
    p = tmp_path / "hp.json"
    p.write_text(_json.dumps(cfg), encoding="utf-8")
    return Settings(_env_file=None, hybrid_prompts_file=str(p))


def test_config_file_default_used_when_no_override(tmp_path):
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    settings = _settings_with_config(tmp_path, {"match_quality": "CONFIG MATCH RULES ABC"})
    adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=settings)
    assert "CONFIG MATCH RULES ABC" in llm.systems[0]     # config-file instruction reached the LLM
    assert '"is_match"' in llm.systems[0]                  # contract still appended


def test_request_override_beats_config_file(tmp_path):
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    settings = _settings_with_config(tmp_path, {"match_quality": "CONFIG RULES"})
    overrides = PromptOverrides(match_quality="REQUEST RULES WIN")
    adjudicate_hybrid(_case(), overrides, llm=llm, store=FakeStore([]), settings=settings)
    assert "REQUEST RULES WIN" in llm.systems[0]
    assert "CONFIG RULES" not in llm.systems[0]


def test_no_config_file_uses_code_default(tmp_path):
    # points at a non-existent file -> {} -> code DEFAULT_MATCH is used
    llm = FakeLLM([{"level": "Low", "is_match": False, "rationale": "no"}])
    settings = Settings(_env_file=None, hybrid_prompts_file=str(tmp_path / "nope.json"))
    adjudicate_hybrid(_case(), PromptOverrides(), llm=llm, store=FakeStore([]), settings=settings)
    assert "same real-world entity" in llm.systems[0]      # phrase from DEFAULT_MATCH
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline_hybrid.py::test_config_file_default_used_when_no_override -v`
Expected: FAIL (config tier not wired; the config phrase isn't in the system string).

- [ ] **Step 3: Modify `app/pipeline_hybrid.py`**

Add the import near the top:

```python
from app.prompt_config import load_hybrid_prompt_config
```

At the start of `adjudicate_hybrid` (right after `parse_case`), load the config and add a resolver:

```python
def adjudicate_hybrid(case, overrides, *, llm, store, settings) -> AdjudicationResult:
    trace: list[str] = []
    parsed = parse_case(case)
    cfg = load_hybrid_prompt_config(getattr(settings, "hybrid_prompts_file", None))

    def instr(step: str):
        # precedence: request override > config-file default > code default (None)
        return getattr(overrides, step) or cfg.get(step)

    blocking = run_blocking_checks(parsed)
    trace.append(f"blocking: {blocking.summary}")
```

Then replace each `overrides.<step>` argument in the `*_h` calls with `instr("<step>")`. Specifically:
- `match_quality_h(parsed, blocking, instr("match_quality"))`
- `risk_classification_h(parsed, blocking, instr("risk_classification"))`
- both no-precedent calls: `no_precedent_disposition_h(parsed, mq, risk, blocking, instr("no_precedent_disposition"))`
- `similarity_judge_h(parsed, retrieved, instr("similarity_judge"))`
- `final_disposition_h(parsed, mq, risk, retrieved, sj, instr("final_disposition"))`

Leave everything else (gates, forced REVIEW, id filtering, trace) unchanged.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline_hybrid.py -v`
Expected: PASS (existing hybrid tests still green — they use `Settings(_env_file=None)` whose default `hybrid_prompts_file` points at `config/hybrid_prompts.json`, which won't exist in the test working dir → `{}` → code defaults, unchanged behavior).

- [ ] **Step 5: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add app/pipeline_hybrid.py tests/test_pipeline_hybrid.py
git commit -m "feat: hybrid prompts resolve request-override > config-file > default"
```

---

### Task 3: `compare.py --prompts` + example config + operational run

**Files:**
- Modify: `compare.py`
- Create: `config/hybrid_prompts.example.json`
- Modify: `.gitignore`
- Test: `tests/test_compare.py`

**Interfaces:**
- Produces:
  - `compare.load_prompts(path: str | None) -> dict` — returns `{}` when `path` is falsy; else the parsed JSON dict (reuses `app.prompt_config.load_hybrid_prompt_config` for validation/safety).
  - `compare.py` gains `--prompts <file>`; in **auto mode** the hybrid POST body becomes `{"case": case, "prompts": <loaded prompts>}`.

- [ ] **Step 1: Write the failing test (append to `tests/test_compare.py`)**

```python
def test_load_prompts_none_and_file(tmp_path):
    from compare import load_prompts
    assert load_prompts(None) == {}
    import json
    p = tmp_path / "pr.json"
    p.write_text(json.dumps({"match_quality": "m", "bogus": "x"}), encoding="utf-8")
    got = load_prompts(str(p))
    assert got == {"match_quality": "m"}     # validated via prompt_config (bogus dropped)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_compare.py::test_load_prompts_none_and_file -v`
Expected: FAIL — `load_prompts` missing.

- [ ] **Step 3: Modify `compare.py`**

Add near the top imports:
```python
from app.prompt_config import load_hybrid_prompt_config
```

Add the helper:
```python
def load_prompts(path: str | None) -> dict:
    """Load a hybrid prompt-override set for auto mode (validated, safe)."""
    return load_hybrid_prompt_config(path) if path else {}
```

In `main()`, add the arg:
```python
    parser.add_argument("--prompts", help="JSON prompt-override file to send to /adjudicate/hybrid (auto mode)")
```

In the auto-mode branch, load once and include in the hybrid body:
```python
    elif args.cases:
        import httpx
        from ingest.ingest import load_rows, _parse_id
        from app.api import row_to_caseinput
        prompts = load_prompts(args.prompts)
        for r in load_rows(args.cases):
            if _parse_id(r.get("ID")) is None:
                continue
            case = row_to_caseinput(r).model_dump()
            a = httpx.post(f"{args.url}/adjudicate", json=case, timeout=300).json()
            b = httpx.post(f"{args.url}/adjudicate/hybrid",
                           json={"case": case, "prompts": prompts}, timeout=300).json()
            expected = _expected_from_case({"REMARKS": r.get("REMARKS")})
            records.append(compare_pair(a, b, expected))
```

(Only the `b = httpx.post(...)` body and the `prompts = load_prompts(...)` line change vs. the current auto-mode loop.)

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_compare.py -v`
Expected: PASS.

- [ ] **Step 5: Create `config/hybrid_prompts.example.json`**

Copy the `prompts` object from `docs/examples/hybrid-payload.example.json` into a standalone file (just the 5 keys, no `case`):

```json
{
  "match_quality": "Decide whether the SCREENED PARTY and the MATCHED LISTED ENTITY are the same real-world entity. Judge primarily on: (1) name equivalence allowing for transliteration, abbreviation (Ltd/Limited, S.A., GmbH, N.V.), word order and diacritics; (2) entity type - a company screened against a named individual (or vice-versa) is NOT the same entity; (3) country/city/address consistency; (4) DOB when present. Use the blocking checks as supporting signals, but override a check when the actual field values clearly contradict it. The vendor match score is unreliable - non-matches also score 98-100. Set is_match=false (Low) only for a clear disqualifier; otherwise is_match=true; when ambiguous, prefer is_match=true and let review decide.",
  "risk_classification": "Classify the listing's risk from its OWN content - read the full verbatim listing, especially 'Reason:'/'Notes:'. Sanctions/SDN/SDGT/terrorism/export-control -> Sanctions/BIS/Terrorism; PEP/SOE official -> PEP; unlicensed/shell bank -> Unauthorized Bank; regulatory/FATF -> Regulatory/SOE/FATF; fraud/tax evasion/trafficking/corruption/ML/convictions -> Adverse Media; else Other. Severity: confirmed sanctions/terrorism -> High; serious criminal adverse media / active PEP -> Medium/High; minor or dated -> Low/Medium.",
  "similarity_judge": "Decide which retrieved PAST cases are genuinely comparable - same beneficiary/entity, or same reason/pattern (e.g. adverse-media tax evasion with similar location and threshold context). Do NOT treat superficial name resemblance as comparable when entity/location/context differ. Empty list is valid.",
  "no_precedent_disposition": "Genuine match, no comparable precedent -> recommend REVIEW (never clear/flag here). Scale confidence to risk severity: high-severity (sanctions/terrorism, active PEP) -> urgent HIGH-confidence REVIEW; low-severity -> lower. Explain the risk and why review.",
  "final_disposition": "Recommend FLAG/REVIEW/CLEAR using the match assessment, GIVEN risk, blocking checks, and cited precedents. If comparable precedents were cleared (likely_not_match) for a different location/entity/name or below-threshold booking, lean CLEAR/REVIEW over FLAG UNLESS risk severity is High -> then REVIEW. Reserve FLAG for a genuine high-risk match with no exonerating precedent. Prefer REVIEW when evidence is weak/conflicting. Cite only case_ids you relied on."
}
```

- [ ] **Step 6: Update `.gitignore`**

Append:
```
# Live hybrid prompt config (per-deployment tuning); .example is committed
config/hybrid_prompts.json
```

- [ ] **Step 7: Run the full suite + commit the code/example**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: PASS.
```bash
git add compare.py tests/test_compare.py config/hybrid_prompts.example.json .gitignore
git commit -m "feat: compare.py --prompts flag + example hybrid prompt config"
```

- [ ] **Step 8: Operational — test BOTH options end-to-end**

Prereqs: models pulled, corpus built, API startable.

Option 1 (per-run prompts via compare):
1. `copy config\hybrid_prompts.example.json config\my_prompts.json` (edit if desired).
2. Start API: `powershell -ExecutionPolicy Bypass -File scripts/run_api.ps1`.
3. `python compare.py --cases data_inbox\history_export.xlsx --url http://127.0.0.1:8000 --prompts config\my_prompts.json` (Ctrl-C after enough cases, or use a trimmed sheet). Record the verdict — this is A vs hybrid+tuned.

Option 2 (tuned as endpoint default):
4. `copy config\hybrid_prompts.example.json config\hybrid_prompts.json` (this is the live default, gitignored).
5. Restart the API so it reloads. POST to `/adjudicate/hybrid` with `{"case": {...}}` (NO prompts) via Swagger — confirm the tuned behavior applies (e.g. correct risk category on a sanctions case). Then `python compare.py --cases ... --url ...` with NO `--prompts` — this is A vs hybrid-with-tuned-defaults.
6. Compare the two verdicts. Stop the API.

- [ ] **Step 9: Tag**

```bash
git tag -a v0.5.0-prompt-config -m "File-based hybrid prompt defaults (config/hybrid_prompts.json) + compare.py --prompts; precedence request>config>default."
```

---

## Self-Review

**Design coverage:**
- Option 1 (`compare.py --prompts`) → Task 3. ✓
- Option 2 (file-based hybrid defaults) → Tasks 1–2 (loader + pipeline resolution). ✓
- Precedence request > config > default → Task 2 (`instr()` resolver) + tests. ✓
- Additive / non-breaking (no file, no --prompts → identical to Plan 4) → Task 1 loader returns `{}`; Task 2 test `test_no_config_file_uses_code_default`. ✓
- Guardrails intact (config value is instruction-only; contract still appended) → unchanged `*_h` functions; Task 2 test asserts `"is_match"` still present. ✓
- Config not PII, live file gitignored + committed example → Task 3 Steps 5–6. ✓
- Malformed config can't break endpoint → Task 1 `load_hybrid_prompt_config` never raises + test. ✓

**Placeholder scan:** none. **Type consistency:** `load_hybrid_prompt_config(path)->dict` used in Tasks 1/2/3; `VALID_STEPS` shared; `instr(step)` returns `str|None` matching `*_h(instruction=None)`; `adjudicate_hybrid` signature unchanged. ✓

**Known/accepted:** existing Plan-4 hybrid tests rely on `Settings(_env_file=None)` defaulting `hybrid_prompts_file` to `config/hybrid_prompts.json` which is absent in the test CWD → `{}`; if a real `config/hybrid_prompts.json` existed at repo root during a test run it could shadow a code default — acceptable (it's gitignored and not present in CI/dev checkouts).
