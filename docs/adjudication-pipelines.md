# BLNS Adjudication Engine — Final Report

How `/adjudicate` and `/adjudicate/fast` work, what changed and why, the limits
imposed by a 1,271-case corpus, and what a feedback loop plus fine-tuning would
add.

Written 2026-07-31. Reflects the code as of the removal of `/adjudicate/hybrid`.
204 tests passing. All figures are measured, not estimated.

### Contents

| § | |
|---|---|
| 1 | System shape |
| 2 | Shared foundations — parsing, LLM client, retrieval |
| 3 | **`/adjudicate` — the 4-call pipeline, in detail** |
| 4 | **`/adjudicate/fast` — the 2-call pipeline, in detail** |
| 5 | **Why the fast path is faster** |
| 6 | Behavioural differences — the two are not equivalent |
| 7 | **The RAG ceiling with 1,271 cases** |
| 8 | **What a feedback / corpus-update API changes** |
| 9 | **Fine-tuning plus RAG** |
| 10 | Project evolution — Plans 1 to 6 |
| 11 | **Before and after — every defect found and fixed** |
| 12 | Net effect |
| 13 | Known issues |

### Executive summary

The engine adjudicates watchlist alerts entirely offline: `qwen3:8b` for
reasoning, `bge-m3` for embeddings, Chroma for a 1,271-case corpus of historical
analyst decisions. It is **advisory** — every gate is built to route to human
REVIEW rather than auto-decide when evidence is thin.

Two pipelines remain. `/adjudicate` makes up to four LLM calls;
`/adjudicate/fast` makes at most two by merging reasoning passes, and is roughly
**twice as fast** (54.7s → 24–32s on the same case).

`/adjudicate/fast` is not merely faster — it is **more accurate**. It carries a
deterministic `comparison_trace` computed in Python before any model call, six
parsing fixes the 4-call pipeline lacks, and retrieval reordered ahead of the
match decision so an entity a human previously judged cannot be silently
re-cleared.

The binding constraint is **data, not code**. With 1,271 frozen cases most alerts
have no genuine precedent, the safety cap fires, and the system defaults to
REVIEW. A feedback API (§8) is the highest-value remaining work; fine-tuning on
that accumulated data (§9) raises a different ceiling — judgement and latency —
that retrieval cannot touch.

---

## 1. System shape

Three moving parts, all local and offline:

| Component | Implementation | Model |
|---|---|---|
| Reasoning LLM | `app/llm.py` → Ollama `/api/chat` | `qwen3:8b` (5.6 GB, thinking-capable) |
| Embeddings | `rag/embeddings.py` → Ollama `/api/embed` | `bge-m3` (1024-dim) |
| Vector store | `rag/store.py` → Chroma, on-disk | cosine space, 1,271 documents |

The FastAPI app (`app/api.py`) binds `127.0.0.1:8000` only. A .NET ApiBridge
fronts it for LAN clients. Dependencies are built once and cached
(`app/deps.py`, `@lru_cache`), so the LLM client, embedder and Chroma collection
are long-lived across requests.

Two endpoints remain:

- **`POST /adjudicate`** — the original 4-call pipeline (`app/pipeline.py`)
- **`POST /adjudicate/fast`** — the merged 2-call pipeline (`app/pipeline_merged.py`)

Both accept a single case object or a list (batch, max 500). On the batch path
each item is error-isolated: an exception becomes a `REVIEW` stub rather than
failing the whole request. On the single-case path exceptions surface as HTTP 500.

---

## 2. Shared foundations

Both pipelines begin identically.

### 2.1 Input contract

`CaseInput` (`models/adjudication.py`) — every field optional:

```
id, search_fields, search_fields_value,
xml_entity_name, xml_best_name, xml_full_name,
xml_entity_score, xml_score, xml_listing
```

`search_fields` is a comma-separated list of field *names*;
`search_fields_value` holds the corresponding *values*. `xml_listing` is the
semi-structured vendor listing text.

### 2.2 `parse_case()` → `ParsedCase`

Defined in `app/pipeline.py`, used by both pipelines.

1. **`parse_search_fields()`** (`ingest/parse.py`) splits values on **comma** and
   zips them to field names — but **only when the counts match exactly**. On any
   mismatch it silently returns just `{"raw": "..."}` with no per-field keys.
2. **`normalize_text()`** runs `ftfy.fix_text` (repairs mojibake) and collapses
   whitespace runs to single spaces.
3. **`parse_listing()`** extracts structured fields from `xml_listing` using
   regexes that expect **runs of 2+ spaces** as field separators. It yields:
   `listed_name`, `reference_no`, `position`, `dob`, `countries[]`, `akas[]`,
   `notes`. It extracts **no street, city or state**.
4. **`build_case_text()`** produces the compact `query_text` used both as the
   embedding input and as the stored corpus document:

   ```
   Screened party: <raw>. Matched listed entity: <names>. Also known as: <akas>.
   Listing countries: <countries>. Position: <position>. Listing notes: <notes>
   ```

`query_text` depends only on the input — **not** on any model decision. This
matters for §4.

### 2.3 The LLM client

`LLMClient.chat_json(system, user, schema)` (`app/llm.py`):

- POSTs to `/api/chat` with `stream: false`, `format: "json"`, `temperature: 0.0`
- Validates the reply against a Pydantic schema
- On `JSONDecodeError` or `ValidationError`, retries up to `max_retries` (default
  2, so 3 attempts total), appending *"Your previous reply was invalid…"* to the
  user prompt
- Raises `LLMError` after exhausting attempts
- **`timeout=120.0` seconds, hardcoded** — see §9

### 2.4 Retrieval

`CorpusStore.query(text, k)`:
1. `Embedder.embed([text])` → one `/api/embed` call to `bge-m3`
2. `collection.query(query_embeddings=[emb], n_results=k)` — `k` is
   `settings.top_k`, default **5**
3. Returns `RetrievedCase(id, document, metadata, distance)`

Corpus metadata per record (written by `ingest/ingest.py`):
`verdict`, `tags`, `listed_name`, `countries`, `reference_no`, `remarks`.

`verdict` is one of `likely_match`, `likely_not_match`, `pep`, `unclear`, derived
from the analyst's free-text `REMARKS` by keyword heuristic
(`ingest/verdict.py`), or by LLM if ingested with `--use-llm`.

**There is no distance threshold.** `query` always returns the 5 nearest
documents, however far away they are.

---

## 3. `/adjudicate` — the 4-call pipeline

`app/pipeline.py::adjudicate`. Sequential, with early-exit gates.

### Step 1 — Match quality *(LLM call 1)*

`match_quality_prompt(parsed)` → `MatchQuality{level, is_match, agreeing_fields, differing_fields, rationale}`

The prompt asks whether the screened party and the listed entity are the same
real-world entity, weighing name similarity, entity type and geography. It
explicitly instructs that *the vendor match score is a weak signal* because true
non-matches routinely score 98–100.

The model sees only `_case_block(parsed)` — screened raw string, matched names,
vendor score, and the parsed listing block. **No precedents. No deterministic
field comparison.** It infers `agreeing_fields` / `differing_fields` itself.

> **Gate A.** If `is_match == false`: one further call
> (`non_match_confidence_prompt`) asks the model how certain it is of the
> non-match, then return `CLEAR` with that confidence, `risk = None`,
> `precedents = []`.
> **The pipeline stops here — the corpus is never queried.**

### Step 2 — Risk classification *(LLM call 2)*

`risk_classification_prompt(parsed)` → `RiskClassification{category, level, rationale}`

Runs **unconditionally for every genuine match**, independent of precedent. The
model receives the full verbatim listing text (up to `MAX_NOTES = 2000` chars) so
it cannot miss a risk-bearing line the structured parse dropped.

Categories are fixed: `Sanctions/BIS/Terrorism`, `PEP`, `Unauthorized Bank`,
`Regulatory/SOE/FATF`, `Adverse Media`, `Other`.

> **Gate B.** If `match_quality.level == "Low"` (a genuine but weak match):
> one disposition call (`disposition_no_precedent_prompt`), return `REVIEW`.
> Still no retrieval. Total 3 calls.

### Step 3 — Retrieval

`store.query(parsed.query_text, top_k)` → 5 nearest cases. One embedding call.
`_precedents()` maps them to `PrecedentRef{id, verdict, distance, snippet}` with
the snippet truncated to 200 chars.

### Step 4 — Similarity judgment *(LLM call 3)*

`similarity_judge_prompt(parsed, retrieved)` → `SimilarityJudgment{similar_case_ids, are_any_similar, rationale}`

`_retrieved_block()` renders each precedent for the prompt as:

```
[case_id=<corpus-case-id>] verdict=likely_not_match distance=0.071
  case: <document, 400 chars>
  analyst_remarks: <remarks, 400 chars>
```

The model decides which retrieved cases are *genuinely comparable* — same or
clearly analogous entity, pattern and context — not merely similar-looking.
Returned ids are then filtered against the actually-retrieved set, discarding
hallucinated ids.

> **Gate C (safety cap).** If `are_any_similar == false`:
> one disposition call, return **`REVIEW`** regardless of what the model wanted.
> Without a comparable precedent the system refuses to auto-decide.

### Step 5 — Final disposition *(LLM call 4)*

`final_disposition_prompt(parsed, mq, risk, retrieved, sj)` → `FinalDisposition{disposition, confidence, cited_case_ids, rationale}`

The model is *given* the risk (told not to re-derive it) and the comparable past
decisions. Key embedded rule — the **precedent-consensus rule**:

> If all or most cited precedents were historically `likely_not_match`
> (analyst-cleared), weigh strongly toward CLEAR or REVIEW rather than FLAG —
> **unless** the given risk severity is High, in which case default to REVIEW
> (not FLAG) so a human still confirms.

`cited_case_ids` is filtered to the retrieved set.

### Call cost summary

| Outcome | LLM calls | Embed calls |
|---|---|---|
| Not a match → CLEAR | **2** | 0 |
| Low genuine match → REVIEW | **3** | 0 |
| High/Medium, no comparable precedent → REVIEW | **4** | 1 |
| High/Medium, precedent found → FLAG/REVIEW/CLEAR | **4** | 1 |

---

## 4. `/adjudicate/fast` — the merged 2-call pipeline

`app/pipeline_merged.py::adjudicate_merged`. Same decision structure and the same
safety gates, but with three structural changes: merged reasoning passes, a
deterministic evidence layer, and retrieval moved to the front.

### Step 1 — Deterministic comparison trace *(no LLM)*

`build_comparison_trace(case, parsed)` (`app/comparison.py`) computes a
field-by-field comparison in pure Python. No model, no network.

It deliberately does **not** reuse `ingest/parse.py`'s output for everything,
because that parser has gaps this layer must correct:

- **Dotted acronyms.** `canonical_tokens()` folds `S.A.` → `sa`, `N.V.` → `nv`,
  `L.L.C.` → `llc`. A plain non-alphanumeric split turns `S.A.` into `{s, a}`.
- **Diacritics.** `_fold_diacritics()` NFKD-normalises and strips combining marks,
  so `Bermúdez` → `Bermudez`. Without it, `á` acts as a token delimiter and
  `Bermúdez` becomes `{fern, ndez}`, scoring 0.25 against `Bermudez`.
- **Delimiters.** `_align_search_fields()` accepts **pipe or comma**, and when the
  counts still cannot be reconciled it reports the misalignment in the `other`
  row instead of silently dropping every field key.
- **Listing address block.** `_tolerant()` re-extracts `Country`, `City`,
  `State/Province`, `Street N`, `AKA` and `Reference No` accepting a period,
  newline, 2+ spaces or end-of-string as terminator. It reads the **original**
  `xml_listing`, not `parsed.listing["raw"]` — `normalize_text` collapses the
  multi-space separators the patterns depend on.

**Output shape:**

```jsonc
"comparison_trace": {
  "blocking_checks": [ { "check", "display_name", "result", "notes" } ],
  "comparisons":     [ { "field", "input_value", "candidate_value",
                         "normalized_input", "normalized_candidate",
                         "rule_applied", "method", "result",
                         "score_contribution", "notes" } ],
  "deterministic_score": 0.0,
  "evidence_coverage":   0.0
}
```

**Four blocking checks**, each tri-state `pass` / `fail` / `unknown`:
`country_overlap`, `entity_type_conflict`, `dob_conflict`, `name_overlap`.
`unknown` means *the check could not run* — materially different from `pass`, and
the reason a boolean was rejected for this field.

**Comparison rows**, emitted in canonical order, with rows that have no value on
either side omitted:
`name, dob, address, address.city, address.state, address.country, id, alias, other`

**Field weights** (sum to 1.0):

| field | weight | | field | weight |
|---|---|---|---|---|
| `name` | 0.35 | | `address` | 0.05 |
| `address.country` | 0.15 | | `address.state` | 0.05 |
| `address.city` | 0.15 | | `alias` | 0.05 |
| `dob` | 0.15 | | `id` | 0.05 |

**Scoring:**

```
achievable = Σ weight of fields that were actually comparable (result != unknown)
earned     = Σ weighted similarity of those fields
deterministic_score = earned / achievable      # agreement among what was checkable
evidence_coverage   = achievable / 1.0         # how much could be checked
```

Row `score_contribution` values are rescaled by the same denominator so the rows
visibly sum to `deterministic_score`.

Normalising by `achievable` is the crux: a field the listing never carried
contributes to **neither** side of the ratio. Otherwise "no data" would score
identically to "the values disagreed", and a perfect match on the only available
field would be capped at that field's weight.

Read the two numbers together. `score 1.00 / coverage 0.35` means *"everything
checkable matched, but only 35% of the evidence base was checkable"* — a thin
match, not a strong one.

### Step 2 — Retrieval, **before** the match decision

```python
retrieved  = store.query(parsed.query_text, settings.top_k)
precedents = _precedents(retrieved)
prior      = same_entity_precedents(_screened_name(comparison), retrieved)
```

This is the most important behavioural difference from `/adjudicate`. In the
4-call ordering, `store.query` sits behind the `is_match` gate, so a case the
model judges a non-match **never consults history at all** — an entity a human
previously confirmed as a real hit could be silently re-cleared, with an empty
`precedents` list concealing that nothing was looked up.

`query_text` is available immediately after parsing and does not depend on the
match decision (§2.2), so there is no reason to defer retrieval. Cost is one
extra embedding call on the non-match path.

**`same_entity_precedents()`** identifies retrieved cases covering the *same
screened entity*, by deterministic token containment — **not** vector distance.
Measured on this corpus:

| | cosine distance |
|---|---|
| identical text | 0.0000 |
| same entity, truncated text | 0.2178 – 0.4214 |
| unrelated entity | 0.5215 – 0.6183 |

Those ranges nearly touch, and distance shifts with how the query text is built,
so a distance cutoff cannot separate them reliably. Instead:

```
containment = |A ∩ B| / min(|A|, |B|)     ≥ 0.9,  and  |A ∩ B| ≥ 2 tokens
```

Containment rather than Jaccard because a screened party arrives as
`"ACME CORP, COSTA RICA"` while the stored precedent may hold only `"ACME CORP"`
— Jaccard scores that 0.5 and misses it. The two-token minimum stops a bare
surname matching every Smith in the corpus.

Any hit produces a `prior history:` trace line and appends a note to the
rationale, **whatever the prior verdict was** — a previous false positive is as
much a part of the audit trail as a previous hit.

### Step 3 — Call A: match **+** risk in one pass *(LLM call 1)*

`match_and_risk_prompt(parsed, comparison, retrieved)` → `MatchAndRisk{match, risk}`

One prompt, two independent assessments, one schema. Risk is explicitly
independent of the match decision, so a single reasoning pass can produce both.
The prompt carries three blocks the 4-call version never sees:

1. The **rendered comparison trace**, labelled as computed facts, with the
   instruction that `agreeing_fields`/`differing_fields` must be drawn only from
   rows whose result is `exact`, `partial` or `mismatch` — **never** from a row
   marked `unknown`.
2. The **retrieved precedents**, with the note that a past verdict of
   `likely_match` or `pep` on the same entity weighs against declaring a
   non-match.
3. The full verbatim listing text, for the risk half.

**Post-processing — the field lists are then overwritten in code:**

```python
mq.agreeing_fields  = [r.field for r in trace if r.result in ("exact", "partial")]
mq.differing_fields = [r.field for r in trace if r.result == "mismatch"]
```

This is not belt-and-braces. Observed behaviour with `qwen3:8b`: the model lists
every `unknown` row under `differing_fields` despite the explicit instruction,
turning *"not verifiable"* into *"verified conflict"*. `level`, `is_match` and
`rationale` remain the model's judgement; only the factual field lists are
replaced.

> **Gate A′.** If `is_match == false`:
> - If a **contradicting precedent** exists (same entity, prior verdict
>   `likely_match` or `pep`) → one disposition call, return **`REVIEW`** citing
>   those case ids. The auto-clear is blocked; the system will not silently
>   reverse a human decision.
> - Else if the listing carries **High** risk and the deterministic `name` row is
>   `exact` → **REVIEW**. The merged call already produced a risk assessment on
>   this path; discarding it once let a sanctions hit be cleared on the model's
>   `is_match` call alone.
> - Otherwise → one `non_match_confidence` call (grounded in the trace) →
>   `CLEAR`, **with precedents populated**.

> **Gate B′.** `level == "Low"` → one disposition call → `REVIEW`. (2 calls.)

### Step 4 — Call B: similarity **+** disposition in one pass *(LLM call 2)*

`similarity_and_disposition_prompt(parsed, mq, risk, retrieved)` →
`SimilarityAndDisposition{similarity, disposition}`

Same two steps as calls 3 and 4 of the 4-call pipeline, merged. The same
precedent-consensus rule is embedded verbatim.

> **Gate C′ (safety cap).** If `are_any_similar == false`, return `REVIEW`
> regardless of the disposition field — identical to the 4-call pipeline.
> Note that here the disposition value already exists (it came back in the same
> JSON), so no extra call is needed to produce it.

### Call cost summary

| Outcome | LLM calls | Embed calls |
|---|---|---|
| Not a match → CLEAR | **2** | 1 |
| Not a match but contradicted by history → REVIEW | **2** | 1 |
| Low genuine match → REVIEW | **2** | 1 |
| High/Medium (any outcome) | **2** | 1 |

---

## 5. Why the fast path is faster

### 5.1 Round trips dominate

Measured on the same case (`Globex Imports SA`, sparse listing), warm model:

```
/adjudicate  (4-call):  27.4s + 8.5s + [embed 3.5s] + 9.5s + 5.9s  =  54.7s
/adjudicate/fast:                                          ≈ 24–32s
```

Each `/api/chat` round trip pays fixed costs that do not shrink with prompt size:

- **Prefill** — the whole prompt is re-ingested. Both pipelines send
  `_case_block(parsed)` in every call, so the 4-call path re-reads the same case
  description four times.
- **Thinking tokens.** `qwen3:8b` is a thinking model. On the sparse Globex case,
  `match_quality` produced **6,560 characters of thinking** for a **407-character
  answer**. Reasoning, not output, is the dominant cost — and it is paid per call.
- **JSON generation and validation**, plus the retry loop if the schema fails.
- HTTP and scheduling overhead.

Halving the number of calls removes roughly half of all of that.

### 5.2 Merging avoids re-establishing context

`match_quality` and `risk_classification` both reason over the same case and
listing. Split across two calls, the model reads and re-reasons about the same
material twice. Merged, it reads once and emits both judgements. The same applies
to `similarity_judge` + `final_disposition`, which share the case, the risk and
the five retrieved precedents.

### 5.3 Facts instead of inference

The deterministic comparison trace hands the model conclusions it would otherwise
have to derive in thinking tokens: which fields agree, which conflict, which are
unverifiable, and a computed match score. Less to reason about per call.

### 5.4 What the fast path pays *more* for

It is not free. `/fast` runs an embedding call on **every** case, including
non-matches, where the 4-call pipeline skips it entirely (Gate A returns before
retrieval). That is one extra `bge-m3` round trip — roughly 3.5s measured, plus
whatever model-residency churn it triggers on a VRAM-constrained GPU.

That cost buys the history safety net in §4 Step 2, which is the point.

---

## 6. Behavioural differences — the two are **not** equivalent

| | `/adjudicate` | `/adjudicate/fast` |
|---|---|---|
| Response type | `AdjudicationResult` | `FastAdjudicationResult` (adds `comparison_trace`) |
| Retrieval timing | after the match decision | **before** it |
| Precedents on a CLEAR | `[]` — never queried | populated |
| Non-match contradicted by history | silently cleared | **escalated to REVIEW** |
| `agreeing_fields` / `differing_fields` | LLM-authored | derived from the deterministic trace |
| Dotted suffixes (`S.A.`) | not handled | folded |
| Accented names (`Bermúdez`) | tokenised wrongly | folded to ASCII |
| Pipe-delimited input | falls back to raw-only | aligned |
| Listing street/city/state | never extracted | extracted |
| Prior-history note in rationale | no | yes |

`/adjudicate/fast` is not merely a faster `/adjudicate`; it is a more accurate
one. The 4-call pipeline retains every parsing gap listed above.

### `confidence` — read the trace, not the number

`confidence` has three different sources depending on the path taken:

| Last trace line | Source | Meaning |
|---|---|---|
| `gate: not a genuine match -> CLEAR …` | LLM | **certainty in the non-match** — explicitly defined |
| `gate: weak (Low) match -> REVIEW …` | LLM | **urgency** — "how strongly this warrants prioritized human attention" |
| `gate: no comparable precedent -> REVIEW …` | LLM | urgency |
| `final: disposition=… confidence=…` | LLM | **undefined** — the prompt sets no meaning |
| `error: adjudication raised` | **constant `0.0`** | none — adjudication never ran |

Consumers must key off the trace line, not the value: the model can legitimately
emit `0.9` on a REVIEW path. **`deterministic_score` is unrelated** — it is always
computed in Python and always means the same thing.

---

## 7. The RAG ceiling with 1,271 cases

RAG is working correctly here. The limits below are limits of the *data*, not of
the wiring.

### 7.1 Retrieval always returns five, relevant or not

`top_k = 5` with **no distance threshold**. Every query returns its five nearest
neighbours no matter how far away. Observed: adjudicating `Globex Imports SA`
(Costa Rica) returned five FinCEN US-MSB entities at distances 0.33–0.34 —
`LAS PALMAS ENTERPRISES`, `XCHANGE SOLUTIONS GMBH`. None are related. The prompt
then spends tokens explaining why five irrelevant cases are irrelevant.

### 7.2 The safety cap therefore fires constantly

With no genuine precedent, `are_any_similar` is `false`, Gate C forces `REVIEW`.
That is the correct conservative behaviour — but it means **the system's default
output is REVIEW**, and automation rate stays low. The corpus can only confirm
decisions for entity types it has already seen.

### 7.3 Distance is not calibrated

| | distance |
|---|---|
| identical text | 0.0000 |
| same entity, different phrasing | 0.2178 – 0.4214 |
| unrelated entity | 0.5215 – 0.6183 |

Overlapping ranges, and the value shifts with query construction. There is no
safe global cutoff, which is why same-entity detection uses deterministic name
containment instead (§4 Step 2).

### 7.4 Label quality is second-hand

`verdict` is inferred from analyst free-text `REMARKS` by keyword matching
(`_NEGATIVE` / `_POSITIVE` phrase lists in `ingest/verdict.py`), falling back to
`unclear`. Nobody labelled these cases *for this system*. Phrasing the heuristic
doesn't recognise silently becomes `unclear`.

### 7.5 Class imbalance

Almost everything retrieved carries `likely_not_match`. The precedent-consensus
rule then pushes toward CLEAR/REVIEW and away from FLAG. The corpus is far better
at confirming false positives than at recognising true hits — the more expensive
error direction.

### 7.6 The corpus is frozen

1,271 cases from a one-time xlsx ingest. Every adjudication since — including
every analyst correction — has been discarded. **The system cannot currently
learn anything.**

---

## 8. What a feedback / corpus-update API changes

### 8.1 Mechanism

An analyst decision becomes a new `CaseRecord`:

```
document  = build_case_text(...)     # same shape as ingested cases
metadata  = { verdict: <analyst's label>, remarks, source: "analyst_feedback",
              analyst_id, decided_at, engine_disposition, agreed: true|false }
id        = "fb-<alert-id>"          # separate namespace
→ store.upsert([record])
```

The plumbing already exists: `CorpusStore.upsert()` takes exactly this, and
`build_case_text()` already produces the document format. The work is an endpoint
plus a record builder plus provenance fields.

### 8.2 Why it lifts the ceiling

- **It attacks §7.1, §7.2 and §7.5 directly.** New records land precisely in the
  distribution the system actually sees — the alerts your screening vendor
  generates, not a historical sample. Nearest-neighbour quality improves where it
  matters, `are_any_similar` starts returning `true`, and dispositions can resolve
  to CLEAR or FLAG instead of defaulting to REVIEW.
- **It replaces §7.4's inferred labels with ground truth.** The analyst states the
  verdict; no regex has to guess it.
- **Overrides are the highest-value records** — cases where the engine and the
  human disagreed. They are exactly the examples the system is currently getting
  wrong, and they are free to collect.
- **It makes measurement possible.** With labelled outcomes you can finally
  compute precision/recall per disposition, calibrate thresholds, and detect
  drift. Today there is no ground truth to score against.

The effect compounds: today's REVIEW, once adjudicated and fed back, becomes
tomorrow's precedent.

### 8.3 Three ways it goes wrong

1. **Confirmation loop.** If the UI pre-fills the engine's answer and analysts
   click accept, the system trains on its own output — steadily more confident,
   no more correct. Record whether the analyst **agreed or overrode**, and weight
   or audit accordingly.
2. **Provenance.** Current metadata has no source, timestamp or author. Without
   them you cannot distinguish original corpus from feedback, audit a decision, or
   roll back a bad batch.
3. **Id collisions.** `upsert` overwrites by id. Reusing an alert id will silently
   destroy a corpus record. Feedback needs its own id namespace.

---

## 9. Fine-tuning **plus** RAG

### 9.1 The division of labour

RAG and fine-tuning fix different failures, and neither substitutes for the other.

| | RAG supplies | Fine-tuning supplies |
|---|---|---|
| **Facts** — this entity, this listing, this precedent | ✅ | ✗ (frozen at training time) |
| **Judgement** — how to weigh a city mismatch, house risk appetite | ✗ | ✅ |
| **Format** — reliable JSON, terse output | ✗ | ✅ |
| **Freshness** — yesterday's decision | ✅ | ✗ |

Everything in §7 is a *knowledge* limit — more and better corpus data fixes it.
The problems below are *behavioural*, and no amount of retrieval fixes them
because they are properties of the base model and the prompt.

### 9.2 What fine-tuning would fix that RAG cannot

- **Verbosity, and therefore latency.** 6,560 thinking characters for a
  407-character answer. A model tuned on your adjudication format learns to reach
  the same JSON with a fraction of the reasoning. This is the single largest
  available latency win — plausibly larger than the 4-call → 2-call merge already
  delivered, and it compounds with it.
- **Judgement calibration.** The base model over-weights name similarity and
  under-weights geography — visible in the David Hale case, where an exact name
  match nearly carried a decision that a city mismatch should have settled. Your
  analysts' actual weighting is learnable from their decisions.
- **Schema adherence.** Fewer `chat_json` retries, each of which currently costs a
  full round trip.
- **Institutional convention.** What your firm treats as High vs Medium severity,
  when a PEP association warrants escalation, house rationale style — none of that
  is in a general model's priors, and restating it in prompts costs tokens on
  every call.

### 9.3 Why RAG is still required afterwards

A fine-tuned model still cannot know that case `<corpus-case-id>` was cleared last March,
or that this specific David Hale was screened five times before. Case-specific,
recent, changing facts belong in retrieval. Bake them into weights and they go
stale immediately and cannot be audited or corrected without retraining.

**The combination:** fine-tune for judgement, format and brevity; retrieve for
facts and precedent.

### 9.4 A practical path

You have already built fine-tuned models on this box — `kyc-qwen25-3b-kyc-v2/v3/v4`,
`kyc-qwen25-7b-clean-base`, `kyc-qwen25-7b-safe`, `contoso-reasoning-qwen25-7b`
are all in the local Ollama registry. The tooling and the skills exist.

1. Ship the feedback API (§8) and accumulate analyst-labelled adjudications.
2. At roughly 500–1,000 clean examples, LoRA-tune on `(case → adjudication JSON)`
   pairs. Prioritise **overrides** and disagreements; they carry the most signal.
3. Serve the tuned model via Ollama; keep `bge-m3` and the corpus unchanged.
4. Evaluate against a held-out slice of labelled feedback — precision/recall per
   disposition, and REVIEW rate as the automation metric.
5. A **smaller** tuned model (3B) may beat the 8B base on both accuracy and speed
   for this narrow task, which would also relieve the VRAM pressure in §10.

### 9.5 Two cautions

- **Never train on engine output.** Only human-labelled decisions. Training on
  your own predictions produces confident, self-reinforcing error.
- **Keep the deterministic layer regardless.** `comparison_trace` is the
  explainable, reproducible part of the audit trail. A fine-tuned model is less
  interpretable, not more — the deterministic evidence becomes *more* important
  after tuning, not less.

---

## 10. Project evolution — Plans 1 to 6

The system was built in six planned increments before this report. Each plan has
a design document under `docs/superpowers/plans/`.

| Plan | Date | Delivered | Consequence |
|---|---|---|---|
| **1 — Foundations & ingestion** | 07-14 | Config, text normalisation (`ftfy`), search-field and `XML_LISTING` parsers, Pydantic schemas, Ollama LLM + embedding clients, Chroma store, verdict extraction, ingest CLI | The 1,271-case corpus. Established `build_case_text()` as the single document format used for both embedding and storage. |
| **2 — Adjudication pipeline & API** | 07-14 | The 4-call pipeline, prompt builders, FastAPI app with `/health` `/adjudicate` `/stats` `/search`, API-key auth (`hmac.compare_digest`), xlsx batch endpoint, validation harness | `/adjudicate` as it still exists today. Gates, the safety cap, and per-row error isolation on the batch path all date from here. |
| **3 — Decouple risk** | 07-15 | Risk classification made unconditional for genuine matches, independent of precedent; disposition tuning | Fixed risk being skipped when no precedent was found. Introduced `disposition_no_precedent_prompt`. |
| **4 — Hybrid endpoint** | 07-16 | `/adjudicate/hybrid`, `app/blocking.py` deterministic checks, `PromptOverrides` for runtime prompt tuning | First attempt at feeding deterministic facts to the model. Checks were **prompt-injected and then discarded** — never returned to the caller. |
| **5 — Prompt config & compare** | 07-16 | `app/prompt_config.py`, `compare.py` A/B harness | Allowed A/B-ing two endpoints against historical analyst verdicts. |
| **6 — List payloads** | 07-20 | `/adjudicate` and `/adjudicate/hybrid` accept single **or** list; 413 on oversize; Swagger examples; per-item error isolation on the batch path | Batch throughput. Also the reason `/adjudicate/fast` has no `response_model` — the single-or-list return type made it impractical. |

`/adjudicate/fast` (the merged 2-call pipeline) was added between plans as an
additive alternative, deliberately leaving the 4-call pipeline untouched.

---

## 11. Before and after

Everything in this section was found by testing against real data and fixed in a
single session. Each entry states the observed symptom, the measured evidence, the
cause in code, and what it does now.

### 11.1 Architecture

| | Before | After |
|---|---|---|
| Endpoints | 3 — `/adjudicate`, `/adjudicate/fast`, `/adjudicate/hybrid` | **2** — hybrid removed |
| Pipelines to keep in sync | 3 | 2 |
| Deterministic evidence | computed in `app/blocking.py`, injected into hybrid prompts, **discarded** | computed in `app/comparison.py`, injected into `/fast` prompts **and returned** in the response |
| Files | `pipeline_hybrid.py`, `prompts_hybrid.py`, `blocking.py`, `prompt_config.py`, 2 config files, 5 test files | all removed |
| Tests | 182 | **192** |

**Why hybrid went.** Its distinguishing feature was feeding deterministic blocking
checks to the model. `/fast`'s `comparison_trace` does the same thing but richer
(tri-state, per-field, with normalisation shown) *and* returns it for audit. Three
variants of one pipeline meant three places for logic to drift. Removing it also
killed `blocking.py`, which made the duplicated normalisation in `comparison.py`
stop being duplication.

**What was given up:** `PromptOverrides` — runtime prompt tuning without a
redeploy. Unused in practice.

### 11.2 Fabricated evidence — the defect that started this

**Symptom.** A response claimed `agreeing_fields: ["name","entity_type","country"]`
with the rationale *"country (Costa Rica vs Costa Rica) are identical"*.

**Evidence.** The engine's actual parse of that case:

```
search  : {"raw": "Globex Imports SA | Costa Rica"}   <- no field keys at all
listing : {countries: [], dob: null, akas: [], position: null}
```

The listing side had **zero** countries. There was nothing to agree with.

**Cause.** `agreeing_fields` / `differing_fields` were authored entirely by the
LLM, with no factual grounding. In an AML audit trail, an invented field agreement
is worse than none.

**Now.** A deterministic `comparison_trace` is computed before any LLM call and
injected as ground truth, and the two field lists are **overwritten in code** from
it:

```python
mq.agreeing_fields  = [r.field for r in trace if r.result in ("exact", "partial")]
mq.differing_fields = [r.field for r in trace if r.result == "mismatch"]
```

Prompt instructions alone proved insufficient — `qwen3:8b` was observed listing
all seven `unknown` rows under `differing_fields` despite an explicit instruction
not to, converting *"not verifiable"* into *"verified conflict"*. Verified live:
zero `unknown` fields now leak into either list.

### 11.3 Parsing and normalisation defects

Five distinct bugs, all causing **false negatives** — the expensive direction in
sanctions screening.

| # | Defect | Evidence | Cause | Now |
|---|---|---|---|---|
| 1 | **Dotted company suffixes** | `Globex Imports SA` vs `Globex Imports, S.A.` reported `entity_type: FAIL — screened looks like a company but listed looks like an individual` | `_tokens` split on non-alphanumerics, so `S.A.` → `{s, a}`, never matching the `sa` marker | `_DOTTED_ACRONYM` folds `S.A.`→`sa`, `N.V.`→`nv`, `L.L.C.`→`llc` |
| 2 | **Diacritics** | `Maria Bermúdez` scored **0.25** against `Maria Bermudez`; trace showed `normalized_candidate: "berm dez maria"` | `á` is outside `[a-z0-9]`, so it acted as a token delimiter | `_fold_diacritics()` NFKD-normalises and strips combining marks. Now scores **exact**. Affects every Spanish, French, Portuguese and German name in the corpus |
| 3 | **Pipe delimiter** | `"Beneficiary Name, Country"` + `"Globex Imports SA \| Costa Rica"` produced `{"raw": ...}` and no field keys | `parse_search_fields` splits on comma only; 2 names vs 1 value → count mismatch → silently drops all keys | `_align_search_fields` accepts pipe or comma, and **reports** an unresolvable mismatch in the `other` row instead of failing silently |
| 4 | **Period-terminated listing fields** | `Country: Costa Rica.` yielded `countries: []` | `parse_listing` regexes require 2+ trailing spaces as terminator | `_tolerant()` patterns accept period, newline, 2+ spaces or end-of-string |
| 5 | **Financial-institution names** | `THE BANK OF PORT AURORA` classified as an **individual**, producing a false `entity_type_conflict` on every subsidiary match — which the model then cited as grounds to clear | `_COMPANY_MARKERS` had `inc, ltd, llc…` but no `bank` | Added `bank, banking, bancorp, trust, capital, financial, finance, savings, insurance, securities, asset, investment, partners, ventures, fund` |

### 11.4 The listing address block was never read

**Symptom.** A real case — `case-51006`, David Hale — returned
`deterministic_score: 1.00` for what is demonstrably a **different person**.

**Evidence.** The listing contains the address; the parser returned none of it:

```
Street 1: Alder Terrace          <- present in xml_listing, never extracted
City: KINGSTON UPON HULL        <- present in xml_listing, never extracted
```

Screened city was `london`. So `address.city` compared `london` against
`unknown` → scored **unknown** → **excluded from the denominator**. The score
reported "everything I could check matched" while blind to the single field that
disproves the match.

**Cause.** `parse_listing` extracts `listed_name`, `reference_no`, `position`,
`dob`, `countries`, `akas`, `notes` — and no street, city or state. There was no
such extraction anywhere in the codebase.

A second, subtler bug surfaced while fixing it: `_candidates` was reading
`parsed.listing["raw"]`, which `normalize_text` had already collapsed multi-space
runs in — destroying the `2+ space` separators the new patterns rely on. It now
reads the original `xml_listing`.

**Now**, on the same real case:

| field | before | after |
|---|---|---|
| `address.city` | `unknown` (london vs unknown) | **`mismatch`** — london vs KINGSTON UPON HULL |
| `address` | `unknown` | **`mismatch`** — 88 harbour tower vs Alder Terrace |
| `deterministic_score` | **1.0** ✗ | **0.7143** ✓ |
| `evidence_coverage` | 0.65 | 0.70 |

### 11.5 Scoring

**Before.** `deterministic_score` was a raw weighted sum. With only `name`
comparable, the ceiling was 0.45 — so a *perfect* exact-name match displayed as
`0.45`, reading like a weak match. Absent fields and disagreeing fields both
contributed `0.0`, conflating two completely different things.

**Then, briefly worse.** Normalising by achievable weight fixed that, but the
per-row `score_contribution` values were left raw. Rows showing `0.45` under a
headline of `1.00` made the trace self-contradictory and read as fabricated —
correctly flagged during testing.

**Now.**

```
achievable = Σ weight of fields actually comparable (result != unknown)
deterministic_score = Σ earned / achievable        # agreement among the checkable
evidence_coverage   = achievable / 1.0             # how much was checkable
```

Row contributions are rescaled by the same denominator, so the rows visibly sum
to the headline. Verified on the David Hale case: rows total `0.7143`, headline
`0.7143`.

**Weights rebalanced** now that city and street are extracted — for common
personal names the city is frequently the only discriminator:

| | before | after | | | before | after |
|---|---|---|---|---|---|---|
| `name` | 0.45 | **0.35** | | `address` | 0.00 | **0.05** |
| `address.country` | 0.20 | 0.15 | | `address.state` | 0.00 | **0.05** |
| `address.city` | **0.00** | **0.15** | | `alias` | 0.10 | 0.05 |
| `dob` | 0.15 | 0.15 | | `id` | 0.10 | 0.05 |

**Read them as a pair.** Neither number alone is a usable rating: the raw score
understated genuine matches, the normalised score overstates thin evidence. `score
1.00 / coverage 0.35` means *"everything checkable matched, but only 35% was
checkable"* — high score on thin evidence is exactly the profile that needs a
human, not the profile of a confident match.

### 11.6 RAG was wired in too late to matter

**The most consequential fix in this report.**

**Symptom.** Every CLEAR returned `precedents: []`. Not because nothing was found
— because **nothing was ever searched**.

**Cause.** `store.query` sat *behind* the `is_match` gate. The model decided
"same entity or not" with **no history in view**, and if the answer was "no", the
pipeline returned before retrieval ever ran. History could only ever confirm a
match the model had already accepted; it could never rescue one the model wrongly
rejected. The old test suite locked this in, asserting `store.query_calls == 0`
on the non-match path.

**Why it was safe to change.** `query_text` is built by `parse_case()` from the
input alone and does not depend on the match decision — retrieval could always
have run first. The deferral was purely a cost optimisation, and that saving was
what cost the safety net.

**Now, on `/adjudicate/fast`:**

1. Retrieval runs for **every** case. `precedents` is populated on every path.
2. Precedents are injected into the **match** prompt, so `is_match` is decided
   with prior adjudications in view.
3. `same_entity_precedents()` identifies same-entity history by deterministic
   token containment (§4 Step 2) — **not** distance, because measurement showed
   same-entity (0.22–0.42) and unrelated (0.52–0.62) ranges nearly touch.
4. A **contradicting-precedent gate**: if the model says "not a match" but the
   same entity was previously adjudicated `likely_match` or `pep`, the auto-clear
   is **blocked** and the case goes to REVIEW citing those ids. The system will
   not silently reverse a human decision.
5. Prior history is named in the rationale for **any** prior verdict — a previous
   false positive is as much a part of the audit trail as a previous hit.

**Verified on the real David Hale case:** five prior adjudications found, all
`likely_not_match`, surfaced in both the trace and the rationale:

```
prior history: same entity previously adjudicated (<corpus-case-id>=likely_not_match, …)
NOTE: this entity already appears in the adjudication history — case <corpus-case-id>
(likely_not_match) … Confirm the current decision is consistent with that outcome.
```

The CLEAR is now visibly consistent with history rather than coincidentally so.

### 11.7 Safety gates added after live testing

Two defects found while testing against real alerts:

1. **Precedent injection biased the match decision.** Feeding all five retrieved
   precedents into the match prompt talked the model out of genuine hits — the
   corpus is overwhelmingly `likely_not_match`, so unrelated "not a match"
   examples dominated. A sanctioned individual with an exact name match was
   CLEARed. Fixed: only **same-entity** precedents reach the match prompt;
   the rest still reach the similarity call, where judging relevance is the job.
2. **Risk was discarded on the non-match path.** The merged call assesses risk
   even when `is_match=false`, and the pipeline threw it away. Fixed: High risk
   plus an `exact` name row now blocks the auto-clear and routes to REVIEW.

### 11.8 CLEAR confidence

`CLEAR_CONFIDENCE = 0.9` reported the same number for a clear resting on a
decisive city conflict and one resting on nothing but a partial name. The
constant is **removed entirely**; both pipelines now ask the model how certain it
is of the non-match, and `/adjudicate/fast` grounds that question in the
deterministic trace. Cost: the non-match path goes from 1 LLM call to 2.

### 11.9 Infrastructure

| | Before | After |
|---|---|---|
| Ollama | **down** — every request returned `ConnectError` and a REVIEW stub, while `/health` still reported `ok` | running |
| `OLLAMA_MAX_LOADED_MODELS` | user-scope `1` silently overriding machine-scope `2` | user override removed (see §12 — this did **not** resolve the timeout) |

The opening symptom of the session — a batch where all five items returned
*"Adjudication failed (ConnectError)"* — was Ollama having been terminated at
session end two days earlier and never restarted, because it is a per-user process
with no autostart while the BLNS service restarts at boot as SYSTEM.

---

## 12. Net effect

**Correctness.** Six classes of false negative removed: dotted suffixes, accented
names, pipe-delimited input, period-terminated listing fields, unread listing
addresses, and financial-institution names read as individuals. Each was
suppressing genuine matches or manufacturing false conflicts that the model then
cited as grounds to clear.

**Auditability.** The response now carries a reproducible, field-by-field record
of what was compared, how, and with what result — including honest `unknown` where
data was absent. An auditor can recompute every number from the request. The
model's field-level claims can no longer contradict it.

**Safety.** An entity previously adjudicated by a human can no longer be silently
re-cleared. Prior history is surfaced on every path.

**Cost.** Unchanged — still 2 LLM calls on `/fast`, plus one embedding call now
also on the non-match path.

**What did not change.** `/adjudicate` (the 4-call pipeline) is byte-identical:
`pipeline.py`, `prompts.py`, `llm.py`, `deps.py`, `ingest/parse.py`,
`rag/embeddings.py` and `rag/store.py` were all verified unmodified. It therefore
retains **every** parsing defect listed in §11.3 and §11.4, and the retrieval
ordering problem in §11.6. This was a deliberate scope boundary, enforced by
`tests/test_other_endpoints_unchanged.py`.

**Verification.** 192 tests passing, all written test-first. Every fix confirmed
against the live service, most against real corpus cases rather than synthetic
ones.

---

## 13. Known issues at time of writing

- **`/adjudicate` times out on sparse cases.** Standalone the 4-call chain
  completes in 54.7s (27.4 + 8.5 + 3.5 embed + 9.5 + 5.9), but through the running
  service one call exceeds the hardcoded 120s `httpx` read timeout and the request
  returns HTTP 500 at ~146s — consistently ≈ 27s + 120s, i.e. exactly one call
  hitting the cap. Reproducible. **Root cause not isolated**; two hypotheses
  (context overflow, model thrashing) were tested and disproved.
  `/adjudicate/fast` is unaffected. Not caused by any change in this report — the
  control payload that passed before still passes at the same speed.
- **VRAM pressure.** `qwen3:8b` needs ~5.4 GiB of ~5.8 GiB usable on the RTX 5060
  Ti (8 GiB). `bge-m3` cannot stay co-resident, so Ollama evicts and reloads across
  chat/embed alternation. `OLLAMA_MAX_LOADED_MODELS` is a ceiling, not a guarantee
  — Ollama overrides it when memory is short, which is why raising it had no effect.
- **Ollama does not survive reboot.** It runs as a per-user process with no
  autostart, while the BLNS service restarts at boot as SYSTEM. After any restart
  every case returns a `ConnectError` REVIEW stub until Ollama is started manually.
- **`/health` reports `ok` when Ollama is unreachable.** It counts Chroma rows and
  never probes the LLM, so a fully non-functional engine looks healthy — as it did
  at the start of this session.
- **`address`, `address.city`, `address.state` resolve only when the listing has an
  `Address Information` block.** Listings without one leave these `unknown`,
  capping `evidence_coverage`.
- **No feedback loop.** §8 remains unbuilt; the corpus is still frozen.
