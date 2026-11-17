# BLNS: The Journey

How a local "teach the model the analysts' verdicts" experiment became a grounded RAG +
deterministic-scoring adjudication engine on one 8 GB GPU (July–September 2026), and then, through
fifteen measured gate pipelines and a model bake-off, into the whitelist + fact-checked AI review
design that was productized as **[ClearScreen](https://github.com/Ark310/clearscreen)** (October 2026).

Every claim below points to its evidence:

- **commit**: a commit subject in this repo (`git log --oneline` finds it)
- **tag**: a git tag
- **file**: a file in this repo
- **session**: a Claude Code session on the build machine, cited by date (transcripts aren't published; their content is paraphrased)
- **notes**: the project's saved working notes from Claude Code memory (paraphrased)
- **report**: a local result report or PDF on the build machine; only aggregate numbers are quoted

The prototype folder, the stand-alone experiments and the October rework were never committed. Their
commits are snapshots dated from the files' real modification times. (The .NET bridge now lives in its
own repo, [blns-api-bridge](https://github.com/Ark310/blns-api-bridge).) Snapshot commits are
dated from the files' real modification times.

```mermaid
timeline
    title BLNS, Jul–Oct 2026
    section Fine-tune
      07 Jul : Export labelled history : LoRA on Mistral-7B
      08 Jul : Qwen2.5-3B QLoRA package : smoke / 10k / realistic-8GB profiles
      13–14 Jul : Full 1-epoch run (134,952 pairs) : GGUF → Ollama : Modelfile guard-rails
    section Pivot to RAG
      14 Jul : Design spec : Plan 1 corpus (v0.1.0)
      15 Jul : 4-call pipeline + API (v0.2.0) : 80% hold-out agreement
      16 Jul : Risk decoupled (v0.3.0) : Hybrid A/B (v0.4.0) : Prompt config (v0.5.0)
      20 Jul : Batch payloads (v0.6.0)
    section Deploy and speed
      21–22 Jul : Localhost service + .NET/IIS bridge : 2-call /adjudicate/fast (~2x)
    section Ground the evidence
      30 Jul – 10 Aug : Deterministic comparison trace : parsing fixes : hybrid removed : reports
    section Deterministic scoring
      16 Sep : Jaro-Winkler points score
      21 Sep : Name floor 0.65, threshold 0.80, DOB/ID rules
      23 Sep : Per-token JW → OFAC-style names : 48/50 on constructed set
    section Gate pipelines
      24–26 Sep : Listing parser v1/v2 : 601-row match test, 0.57 ms/row
      28 Sep : fastv2 score gate + SQLite history : fastv3 0.27 s/row
      29 Sep – 1 Oct : fastv4–4.5 team decisions first : 84% leave-one-out
    section Choose the model
      2–5 Oct : Six local models, prompt variants : 101-alert pack
      6–21 Oct : Local vs ChatGPT vs Groq on made-up cases : 26-hit full flow
    section Fresh start
      22–26 Oct : Client-format whitelist, per-record AI review : → ClearScreen
```

---

## 0. The idea

Screening results from a commercial provider (**LexisNexis WorldCompliance**) produce a steady
stream of *potential matches* between a payment party and a listed entity. Analysts clear most of
them as false positives and write a short remark ("different DOB", "below threshold", "different
location"). Those labelled decisions already existed in a SQL Server table. So why not have a
model learn from them and pre-adjudicate new alerts, on premises, with nothing leaving the machine?

*Evidence:* `prototype/finetune/scripts/export_training_data.py` (query over labelled
true-hit / false-positive / not-sure / whitelist flags plus remarks), and the design spec §1
(`docs/superpowers/specs/2026-07-14-blns-local-llm-adjudication-design.md`).

## 1. First approach: fine-tune a small local model (6–14 Jul)

**What was built**

| Date | Step | Evidence |
|---|---|---|
| 7 Jul | Export labelled alerts into instruction pairs (screened fields, list match, score, reason → verdict + reason + summary). Test/audit rows and contradictory labels are dropped; short remarks get a generic fallback sentence. LoRA script for **Mistral-7B-Instruct**. | commit *feat(prototype): export labelled screening history and LoRA fine-tune (Mistral-7B)* |
| 8 Jul | Replaced with **Qwen2.5-3B-Instruct QLoRA** (Transformers + PEFT + bitsandbytes, 4-bit) sized for the 8 GB card. Added a 50-step smoke test, full-run, adapter test and LoRA merge, then "10,000-step" and "realistic 8 GB" training profiles. | commits *switch to Qwen2.5-3B QLoRA…*, *10,000-step training profile*, *'realistic 8 GB' training profile* |
| 8–13 Jul | Fought the toolchain: repairing the Python stack after the llama.cpp GGUF converter, then diagnosing and recreating the Ollama model from a valid GGUF. | commits *repair the Python stack…*, *diagnose / recreate the Ollama model…* |
| 13–14 Jul | Full-data run: **134,952 pairs, 1 epoch, 33,738 steps, LoRA r=16**. Training loss **1.80 → 0.13**. Merged the adapter, converted to GGUF f16 and served through Ollama. Several model generations were created along the way (`kyc-qwen25-3b-kyc` v1–v4, `kyc-qwen25-7b-*`). | commit *full-data single-epoch…*; trainer state of the final checkpoint; the machine's Ollama model list |
| 14 Jul (morning) | Wrote a Modelfile, then **v3 with strict grounding rules**: use only the current message, never invent URLs, dates or aliases, never claim "analyst reviewed". Also a "safe" base-model Modelfile and a clean **un-tuned** Qwen2.5-7B for A/B. | commits *Ollama Modelfile…*, *Modelfile v3…*, *clean Qwen2.5-7B base Modelfile…* |

**What went wrong**

- On five spot-check cases, the tuned model reproduced **the training data's own boilerplate** as
  its reasoning. The fallback sentence the export inserted for short remarks ("Analyst reviewed all
  available information and confirmed this as …") came back as if it were evidence. The model also
  asserted audit steps that never happened, and one case **degenerated into a 2,465-line
  repetition loop**. *(report: prototype test-results folder, 14 Jul; spot checks only)*
- A low training loss meant it had learned the *format and label distribution*, not grounded
  judgement. The design spec written that afternoon sums it up: the prior build "let the model
  decide everything from scratch and hallucinated". *(file: design spec, "Why the previous
  attempt failed")*
- It **couldn't cite a precedent**. Nothing tied a verdict to a specific past case, which is a
  hard requirement for an auditable compliance trail.
- It **couldn't learn new decisions without retraining**, and on 8 GB even a 3B QLoRA run took
  most of a day. A LoRA of an 8B model needs about 16–20 GB. *(report: hardware assessment, 31 Jul)*

**What was learned.** Case-specific, recent, auditable facts belong in **retrieval**, not in
weights. Fine-tuning might later fix *style and judgement*, but it can't replace precedent.

## 2. The pivot to RAG (14 Jul)

Design spec v0.1 → v0.2 was committed at midday on 14 July (commit *Add design spec for BLNS local
LLM alert adjudication*), together with the original five-box workflow diagram
([`docs/images/workflow.png`](images/workflow.png): match quality → risk → historical decisions → final disposition).

The key decisions (spec §3–4):

- The **LLM still makes the match call**, but it's fenced in. Cleaned structured fields go in,
  **schema-constrained JSON** comes out with Pydantic validation and retry, at low temperature.
- **RAG is grounding, not decoration.** Retrieve the top-k historical remarks, have the LLM
  *judge* whether any are genuinely similar, and require it to **cite the case IDs** it used.
- **Abstain to REVIEW** whenever confidence is low or no comparable precedent exists.
- A new model stack: `qwen3:8b` (reasoning) + `bge-m3` (embeddings) + on-disk Chroma + FastAPI.
  The old fine-tuned models were left untouched.

## 3. Iterations, Plans 1–6 (14–20 Jul)

Each plan is a written, task-by-task document in `docs/superpowers/plans/`, executed with
subagents and tagged when done.

| Plan / tag | Dates | Delivered | Measured |
|---|---|---|---|
| 1 · `v0.1.0-corpus` | 14 Jul | Settings, encoding repair (ftfy), search-field and listing parsers, schemas, Ollama LLM + embedding clients, Chroma store, verdict extraction, ingest + search CLIs | 1,271-case corpus (3 spill-over rows skipped); 54 tests *(tag message)* |
| 2 · `v0.2.0-adjudication` | 14–15 Jul | The 4-call pipeline (match quality → risk → LLM-judged similarity → disposition), FastAPI + Swagger, API key with `hmac.compare_digest`, xlsx batch, leakage-free `evaluate.py` | **80% agreement** with historical verdicts on 10 hold-outs, all errors safe-direction; 90 tests *(tag message)* |
| 3 · `v0.3.0-risk-decoupled` | 15–16 Jul | Risk assessed for every genuine match, independent of precedent; Adverse-Media / Other categories; precedent-consensus rule | 80% with a safer error profile (over-flags became abstain-to-REVIEW); 99 tests *(tag)* |
| 4 · `v0.4.0-hybrid-compare` | 16 Jul | `/adjudicate/hybrid`: deterministic blocking checks + request-configurable prompts with a code-locked JSON contract; `compare.py` A/B harness | 124 tests *(tag)* |
| 5 · `v0.5.0-prompt-config` | 16 Jul | File-based prompt defaults (request > config > default), hot-reloaded | verified live *(tag)* |
| 6 · `v0.6.0-list-payloads` | 20 Jul | Single-or-list payloads, one shared prompt block for hybrid batches, per-item error isolation, 413 on oversized batches | 139 tests *(tag)* |

**A/B result (17–20 Jul, 20 constructed cases).** A (4-call) and B (hybrid) were **79% identical**
(15 of 19 completed). A made the better call on 3 of the 4 divergences: it avoided over-reviewing
coincidences, while B's blocking check mislabelled two banks. B was better on a high-risk
generic-name charity. The decision was **keep A as the default**, with B's caution folded in later.
About 10% of hybrid calls timed out under load. *(report: A-vs-B team summary; notes)*

**Also learned.** Real screened-party data once slipped into a docs example. It was caught by a
scan and replaced with synthetic data the same day (commit *docs: scrub real screened-party data
from examples*). Since then, all examples have been fictional.

## 4. Deploy and speed up (21–22 Jul)

- **Two-tier deployment.** The engine runs as a boot-time scheduled task hard-pinned to
  `127.0.0.1:8000`. An **ASP.NET Core 8 bridge** on IIS is the only front door: whitelisted routes,
  optional API key, 20-minute timeout, no body logging. It was verified end-to-end at about 51–54 s
  per adjudication. The bridge wasn't opened to other machines: that still needs a firewall rule,
  an API key, HTTPS and compliance sign-off. *([blns-api-bridge](https://github.com/Ark310/blns-api-bridge); notes)*
- **Why about 52 s per case?** Measured through Ollama telemetry:
  1. `OLLAMA_MAX_LOADED_MODELS=1` made the chat and embedding models evict each other on every
     case. Setting it to 2 fixed that.
  2. qwen3 *thinking* dominated cost (about 3.4 s vs 0.8 s per call).
  3. A 120 s client timeout with no retry turned slow calls into HTTP 500s.
- **Accuracy gate on speed tricks.** With thinking **off**, hold-out agreement fell from about
  70–80% to **57%** (30 hold-outs), and every regression was CLEAR→REVIEW, so match quality
  needs reasoning. Shrinking `num_ctx` truncated the thinking output and made things slower.
  Those tuning changes were **reverted**, and only the environment setting and a service-script
  fix were kept. *(notes)*
- **`/adjudicate/fast` ("Design 2").** The 4 sequential LLM calls were merged into 2 (match + risk,
  then similarity + disposition) with the same gates. On 20 hold-outs: 80% vs 75% agreement,
  **42.2 s vs 11.5 s** per case, 19/20 identical dispositions (the one difference was CLEAR→REVIEW,
  the safe direction). On a later 100-case comparison: **56% vs 72%** agreement, 30.2 s vs 14.4 s
  (2.1×), 76% identical. *(notes; report: 100-case summary)* This code reached git with the 6 Aug
  commit below.

## 5. Stop the model inventing evidence (30 Jul – 10 Aug)

Testing `/fast` against real-shaped payloads *(sessions 30–31 Jul, 6 Aug, 10 Aug)* turned up the
defect that reshaped the design. A response claimed that *country agreed* ("Costa Rica vs Costa
Rica") when the parsed listing had **no countries at all**: the LLM had authored
`agreeing_fields` itself.

Fixes (commit *feat: deterministic comparison trace and safety gates on /adjudicate/fast*, 6 Aug;
detailed in `docs/adjudication-pipelines.md` §11):

- A **deterministic comparison trace** is computed before any LLM call and injected as ground
  truth. The field lists are **overwritten in code** from it. Instructions alone weren't enough:
  the model kept listing "unknown" fields as conflicts.
- **Five parsing defects, all causing false negatives:** dotted suffixes (`S.A.` → `sa`),
  diacritics acting as token breaks, pipe-delimited search fields silently dropping all keys,
  period-terminated listing fields, and bank / financial words missing from the company markers.
- The listing **address block was never read**, so a different same-named person scored 1.00.
- **Hybrid removed** (three pipelines became two, and tests went from 182 to 192). The trace does
  what the blocking checks did, but it also returns the evidence for audit.
- A **hard-coded CLEAR confidence (0.9) was removed**, so the model now states its own. The user
  also asked for the input to carry the declared **entity type**
  (`xml_entity_type`, authoritative over name-keyword inference) after a corporate was scored as an
  individual *(session 10 Aug; landed in git with the 16 Sep commit)*.
- Two reports were written: the engineering report (now `docs/adjudication-pipelines.md`) and a
  **hardware assessment**. The assessment recommends a single 24 GB GPU (e.g. an RTX 3090) over two
  cards, and CUDA over AMD because of the fine-tuning toolchain. Its main conclusion: RAG is the
  right architecture *regardless* of hardware. The GPU only limits what surrounds it: model size,
  context, concurrency and local fine-tuning.

## 6. Deterministic scoring (16–23 Sep)

The team's benchmark became the screening provider's own name score. So the question shifted
to how good the *deterministic* stage can get before the LLM is even consulted. Each change was
reviewed as a before/after table, security-reviewed, and merged
*(session 16–23 Sep; five security-review sessions 16, 21 and 23 Sep)*.

| Date | Commit | Change |
|---|---|---|
| 16 Sep | *Jaro-Winkler name matching + additive/subtractive points score* | Token-set/Jaccard name similarity replaced by whole-string JW. Points added for agreement and **subtracted** for conflict. |
| 21 Sep | *name evaluation floor, 0.80 match threshold, entity-aware DOB credit* | If the name scores below 0.65, no other field is consulted. Threshold raised from 0.70 to 0.80. |
| 21 Sep | *revise DOB and Identification point values* | DOB ≤ 366 days apart −0.05; > 366 days −0.30; ID match +0.30. |
| 21 Sep | *DOB scores only between two declared individuals* | A DOB is a property of a person, so it's never scored against a company. Score range is now 0.00–1.53. |
| 23 Sep | *per-token Jaro-Winkler (V2)* | Word order no longer matters, so surname-first list entries match. |
| 23 Sep | *OFAC-style name matching; entity-type mismatch −0.30* | Whole-string vs per-part JW, keeping the higher. Parts are anchored on the screened name, with Soundex credit for transliterations. Entity mismatch penalty raised from −0.20 to −0.30. |

**Measured** *(reports, constructed cases labelled by reviewer judgement)*:

- 21 Sep, 27 cases through the live `/fast` endpoint: points verdict and engine verdict agreed on
  20, diverged on 6, and 1 case hit the client timeout at about 132 s. The same 120 s read-timeout
  issue was seen in July.
- 23 Sep, 12 cases, V2 vs OFAC-style names: **7/12 vs 8/12 correct**. V2 missed the long Arabic
  form of a name. OFAC-style caught it but false-matched a person against their own company.
  OFAC-style was adopted, along with the heavier entity-type penalty.
- 23 Sep, 50 cases, deterministic stage only: **48/50 correct, 2 false MATCH, 0 missed**. The two
  misses were same name + DOB in a different country, and two dissimilar names sharing a token
  pattern. The LLM stage wasn't re-run on this build.

## 7. Where it stood on 23 Sep 2026 (the v3 snapshot)

- Endpoints: `/health`, `/corpus/stats`, `/search`, `/adjudicate` (4-call, the proven default),
  `/adjudicate/fast` (trace + 2-call, opt-in), `/adjudicate/batch` (xlsx).
- **368 tests pass** without a GPU or Ollama (the LLM and embeddings are faked).
- The engine ran as a localhost service behind the .NET bridge and is not exposed beyond the
  machine. The bridge still whitelists the retired `/adjudicate/hybrid` route, which is harmless
  but stale.
- Advisory only. Accuracy is **directional**: labels are either keyword-extracted from free-text
  remarks or reviewer judgement on small constructed sets, with about ±10% run-to-run noise.

**What came next (24 Sep).** Real listings arrive unformatted, so the next step was a proper
listing parser rather than more prompt work. That started a second phase.

## 8. Clean input, then gate the LLM (24 Sep – 1 Oct)

The lesson of §5 and §6 was that every decision Python can make reliably should be taken away from
the model. Over the next week the engine grew a series of **gate pipelines**, each a separate endpoint
(`/adjudicate/fastv2` … `fastv4.5`) so it could be compared live with the previous one on the same
inputs. Every version was run against the same 50-row set and, from fastv4 on, a 50-alert
**leave-one-out history test** (each past alert hidden from the history while it is judged).

| Date | Change | Evidence | Measured |
|---|---|---|---|
| 24–25 Sep | Stand-alone **LexisNexis listing parser** v1, then v2: aliases, romanised Chinese / Korean / Arabic / Devanagari names, passport and national IDs read apart from the reference number. | `experiments/parse-test/` | v2 later copied in as `app/ln_parser_v2.py` |
| 26 Sep | **Match-test formatter**: each of our records beside every row its listing parses into, scored by Python only. | `experiments/match-testing/` | **601 rows (100 records): 126 MATCH, 0.57 ms per row** |
| 28 Sep | Country mismatch −0.25, high-risk screened country +0.15; entity type compared only when declared on both sides. | commits *country -0.25…*, *entity type compared only when declared…* | the 601-row test re-run for each variant |
| 28 Sep | **fastv2**: below 0.80 the LLM is not called; same-entity history from SQLite. | commit *feat: /adjudicate/fastv2…* | same 50 rows: `/fast` 30.0 s/row with errors → **7.0 s/row** |
| 28 Sep | **fastv3**: risk rated by policy (`config/risk_sources.json`, 24 source types) instead of by the LLM; exact repeats; one short LLM call. | commit *feat: /adjudicate/fastv3…* | **0.27 s/row, no errors**: 38 of 50 rows cleared by the score alone |
| 29 Sep | **fastv4 → 4.2**: the team's past decisions on the same listing or customer come first, with a THEN-vs-NOW field table; the AI only judges whether the old reason still holds. | commits *fastv4*, *fastv4.1*, *fastv4.2* | fastv4 history test **42/50 (84%)** agreement with the analyst |
| 30 Sep | **fastv4.3 / 4.4**: "should we clear this hit, judging from similar whitelisted hits?"; an AI CLEAR must cite a case that was shown. | commits *fastv4.3*, *fastv4.4* | fastv4.4 history test 40/50; analyst-cleared alerts → CLEAR **34/35** |
| 1 Oct | **fastv4.5** (LexisNexis side only, up to 20 cases, 12,288-token window); v2 parser merged; an AI CLEAR needs a cited case whose reason **Python** confirms still holds; analyst notes read once by the AI into typed reasons, checked by Python at the level the analyst meant (city vs country). | commits *fix: fastv4.5 AI call uses a 12,288-token context window*, *v4.3-v4.5: an AI CLEAR must cite…*, *Read analyst notes once with the AI…* | history grew to 2,271 past alerts |

**Also learned.** fastv4.5's 20-case prompt (about 6,000 tokens) silently overflowed the model's
default 4,096-token window, so every answer failed validation and fell back to FLAG. Safe, but
useless: the fix was an explicit `num_ctx`. *(commit message)*

## 9. Choose the model (2–5 Oct)

With the prompt narrowed to "does this analyst reason still hold?", the remaining question was the
model. One endpoint per model and prompt variant (`/adjudicate/modeltest/<model>`), identical inputs,
thinking length and writing time reported separately from load time. *(commits; model-test reports,
aggregates only)*

| Test | Result |
|---|---|
| fastv4.4 prompt, 2 alerts × 3 runs | qwen3:8b 6/6 but ~56–63 s per call; gpt-oss 20B 3/6 at 12–16 s; **gpt-oss 20B with a modified prompt 6/6 at ~27 s**; qwen3-30b-a3b 5/6 at 77 s; deepseek-r1:8b 4/6; qwen3:4b 3/6 |
| RAM overclock 4800 → 6000 MT/s | gpt-oss call time −21% |
| 10 alerts, original vs modified prompt | gpt-oss 20B modified **9/10** (5/5 "must not CLEAR"); qwen3:8b original 5/10 (0/5) |
| `fast5v2-gpt-oss-20b-low`, 37 alerts × 3 runs | **108/111** right, 2.9 s average AI call; the 3 misses were a 0.79 score-gate edge case, logged as a policy question |
| 101-alert pack (5 Oct) | built by `experiments/model-tests/test-packs/build_pack101.py`; used for the final `pattern-gpt-oss-20b` experiment |

Lesson: with the original prompt, gpt-oss cleared "customer now in Burma" 3/3 times. Changing the
instructions fixed it, but it also showed that the model's word could not be the last word. Python
had to decide contradictions on our side (for example a BC address with country Burma) and confirm
every reason before a CLEAR.

## 10. Local or cloud? (6–21 Oct, made-up data only)

Uncommitted work, captured from the working tree (`validate_ai.py`, `validation/`):

| Date | Comparison | Result |
|---|---|---|
| 6 Oct | local gpt-oss 20B vs public ChatGPT, 8 made-up cases | `validation/manual/report.md` |
| 14 Oct | local gpt-oss 20B vs Groq gpt-oss-120b vs **Groq qwen3.8-27b**, 5 made-up cases | qwen 4/5 alone, **5/5 after Python's checks**; local gpt-oss 2/5 alone, 4/5 after checks; 3.3 s vs 19 s per case |
| 14 Oct | the "complicated case", 3 runs per model | qwen **3/3** right; both gpt-oss models 0/3 (but safely MANUAL); **no false clears by any model** |
| 20–21 Oct | 26 hits through the full flow against 19,992 whitelisted records | 26/26 right for local and Groq, 0 false clears, 21 decided by Python alone; 19.8 s vs 3.9 s per AI call; about $0.18 at Groq paid rates |

**Outcome: a configurable model.** In these tests Groq qwen was the most accurate on the hard cases
and about five times faster per call than the local model. The model call was therefore made
configurable: a local model, or a hosted LLM provider (Groq, as tested). Every comparison here used
invented parties only.

## 11. Fresh start for clients (22–26 Oct)

The last stage rebuilt the engine around the client's own data instead of the screening export
(uncommitted on the build machine; here as dated snapshot commits):

- **`WL_Records`** whitelist in the client's format (`ClientID`, `Unique_ID`, `Screened_Fields`,
  `Screened_Values`, `Matched_Details`, `Analyst_Allow_Reasoning`), loaded with `POST /whitelist/add`
  or `excel_to_whitelist.py`. Every query is scoped to one `ClientID`.
- **`app/matching.py`**: exact repeat → CLEAR; no listing details → REVIEW; score < 0.80 → CLEAR;
  no similar whitelisted record ≥ 80 → REVIEW; otherwise AI review.
- **`app/gateway2.py`**: chunked bge-m3 similarity matched in both directions, with explicit
  penalties (name < 85 −15, DOB −25, country −10, entity-type mismatch rejects) and a per-chunk
  vector cache. Per-alert embedding moved to CPU after measuring GPU contention (3.7 s embed + 17.5 s
  model reload on the shared 8 GB GPU vs 0.2 s on CPU).
- **`app/ai_review.py`**: one strict-JSON AI call **per** similar whitelisted record, so reasoning
  from different cases is never blended; Python then corrects unsupported facts and downgrades an
  unconfirmed "applicable".
- `POST /match/local` (Ollama gpt-oss 20B) and `POST /match/groq` (a configurable hosted LLM provider: Groq qwen3.8-27b, as tested) differ only in
  the chat function. The `/adjudicate/fast*` and model-test routes left the API.
- 26 Oct: ten Swagger cases across three clients, including cross-client isolation and a missing
  `ClientID` (`validation/clients/`; the generated cases came from a real export and are not included).

On 4 Nov this code was moved into the product. Its listing parser is byte-for-byte this repo's
`app/ln_parser_v2.py`, and its scoring engine is `app/comparison.py` with only the import lines
changed. **ClearScreen** 1.0.0 shipped that day; see
[github.com/Ark310/clearscreen](https://github.com/Ark310/clearscreen).

## 12. What carried over, and what didn't

| Kept | Dropped |
|---|---|
| Deterministic score with the 0.80 gate (clears most alerts with no AI) | Fine-tuning (§1) |
| The LexisNexis listing parser v2 | The Chroma RAG corpus over free-text remarks |
| "The AI judges whether the analyst's reason still holds; Python checks every fact" | LLM-classified risk |
| Exact-repeat clearing, abstain to REVIEW | A fixed local model (made configurable: local or a hosted provider) |
| Measuring every change on the same inputs | The IIS .NET bridge (replaced by Caddy + Cloudflare) |

---

### Appendix: what the evidence could not show

- Transcripts of the first RAG sessions (14–22 Jul) are no longer on the machine. That period is
  reconstructed from git, tags, plan documents and the project's saved notes.
- Claude Code sessions after 24 Sep were not exported. Late September and October are
  reconstructed from git, file dates and the local result reports (aggregate numbers only).
- The fine-tuning period had no Claude Code sessions. It is reconstructed from file timestamps, the
  scripts, training state and the local model list.
- Names, companies, addresses and reference numbers in tests and examples were replaced with
  fictional ones for publication. Replacement names were chosen to keep the string-similarity
  scores in the tests identical, but some commit-message prose still quotes the original numbers.
