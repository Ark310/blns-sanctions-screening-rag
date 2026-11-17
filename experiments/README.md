# Experiments (24 Sep – 5 Oct 2026)

Stand-alone scripts that ran beside the engine while the gate pipelines were being built. They lived
outside the repo on the build machine; here they are added at their real dates (see `git log -- experiments`).
Only code is included. The workbooks, PDFs, test packs and result files they read and wrote hold real
screening data and stay local. The numbers below are aggregates from those reports.

| Folder | What it is | Result it produced |
|---|---|---|
| `parse-test/` | **LexisNexis listing parser** v1 and v2 (double-click `.bat` launchers). Reads one listing per Excel row and writes one row per name × address × DOB × ID, with entity type and notes. v2 adds AKA expansion, romanisation of Chinese, Korean, Arabic and Devanagari names, and passport / national IDs read apart from the reference number. | v2 became `app/ln_parser_v2.py` (1 Oct) and, unchanged, the product's parser. |
| `match-testing/` | **Match-test formatter**: lays our side next to every parsed listing row, with the same IDs as the parser, so Python's score can be checked row by row. | **601-row Python-only match test** (100 records): 126 MATCH, **0.57 ms per row**; re-run for the country-risk and entity-declared variants (28 Sep). |
| `model-tests/test-packs/` | `build_pack101.py` rebuilds the 101-alert pack (test-address alerts against five listings, held-out whitelisted alerts and variants of them, Test Pack 2); `run_pack.py` replays a pack through a model-test endpoint, resumes after every call and scores the final answers. | Used for the 5 Oct `pattern-gpt-oss-20b` runs. Names, addresses and alert numbers in `build_pack101.py` are fictional replacements. |

## Measured results across the gate pipelines and model tests

| When | Test | Result |
|---|---|---|
| 26 Sep | 601-row match test, Python scoring only | 0.57 ms per row |
| 28 Sep | Same 50 rows: `/fast` vs `fastv2` vs `fastv3` | 30.0 s → 7.0 s → **0.27 s per row**; fastv3 no errors, 38/50 cleared by score alone |
| 29 Sep | fastv4 leave-one-out history test (50 real past alerts, each hidden from the history) | **42/50 (84%)** agreement with the analyst |
| 30 Sep | fastv4.4 history test | 40/50; analyst-cleared → CLEAR 34/35 |
| 2 Oct | Model bake-off, fastv4.4 prompt, 2 alerts × 3 runs | qwen3:8b 6/6 (~56–63 s), gpt-oss 20B 3/6 (12–16 s), gpt-oss 20B modified prompt 6/6 (~27 s), qwen3-30b-a3b 5/6 (77 s), deepseek-r1:8b 4/6, qwen3:4b 3/6 |
| 2 Oct | CPU/RAM overclock re-run | gpt-oss −21% per call |
| 2 Oct | 10 alerts, original vs modified prompt | gpt-oss modified 9/10; qwen3:8b original 5/10 |
| 2 Oct | `fast5v2-gpt-oss-20b-low`, 37 alerts × 3 | 108/111, 2.9 s average AI call |
| 14 Oct | Made-up hard cases, local vs Groq (`validation/`) | Groq qwen3.8-27b 5/5 after checks and 3/3 on the complicated case; **best in the tests** |
| 20–21 Oct | 26 hits vs 19,992 whitelisted records | 26/26 for local and Groq, 0 false clears; 19.8 s vs 3.9 s per AI call |

The Groq comparisons (`Groq Test` on the build machine) had no code of their own beyond
`validate_ai.py` and `run_hits_test.py` at the repo root; their 20,000-record workbook is data and is
not included.
