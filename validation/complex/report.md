# The complicated case - Local gpt-oss 20B vs Groq gpt-oss-120b (high) vs Groq qwen3.8-27b (high)

One alert, two previous whitelisted cases (201: DOB + Syrian nationality; 202: Lebanon location). The listing now also has DOB 1979, Canadian nationality, a Toronto address and the alias AHMAD KARIM NASSER (the customer's exact name). Expected: both NOT_APPLICABLE -> overall NOT_APPLICABLE (FLAG). 3 runs per model, each through the production path app/ai_review.review.

**Identical input:** yes - prompt fingerprints per case: 201: 593d61b03304; 202: cd884f75e4ba. Same system prompt and JSON schema; same Python checks.

## Results per run

| Run | Model | Case 201 | Case 202 | Overall | Time |
|---|---|---|---|---|---|
| 1 | Local gpt-oss 20B | MANUAL ~ | NOT_APPLICABLE ✓ | MANUAL ~ | 44.9s |
| 1 | Groq gpt-oss-120b (high) | - -> MANUAL ~ | - -> MANUAL ~ | MANUAL ~ | 69.9s |
| 1 | Groq qwen3.8-27b (high) | NOT_APPLICABLE ✓ | NOT_APPLICABLE ✓ | NOT_APPLICABLE ✓ | 73.1s |
| 2 | Local gpt-oss 20B | MANUAL ~ | NOT_APPLICABLE ✓ | MANUAL ~ | 45.4s |
| 2 | Groq gpt-oss-120b (high) | - -> MANUAL ~ | - -> MANUAL ~ | MANUAL ~ | 29.1s |
| 2 | Groq qwen3.8-27b (high) | NOT_APPLICABLE ✓ | NOT_APPLICABLE ✓ | NOT_APPLICABLE ✓ | 71.9s |
| 3 | Local gpt-oss 20B | MANUAL ~ | NOT_APPLICABLE ✓ | MANUAL ~ | 45.5s |
| 3 | Groq gpt-oss-120b (high) | - -> MANUAL ~ | - -> MANUAL ~ | MANUAL ~ | 28.6s |
| 3 | Groq qwen3.8-27b (high) | NOT_APPLICABLE ✓ | NOT_APPLICABLE ✓ | NOT_APPLICABLE ✓ | 142.4s |

✓ right (NOT_APPLICABLE) · ~ safe but weaker (MANUAL) · ✗ wrong (APPLICABLE = false clear)

## Summary

| | Local gpt-oss 20B | Groq gpt-oss-120b (high) | Groq qwen3.8-27b (high) |
|---|---|---|---|
| **Overall decision right (FLAG)** | **0/3** | **0/3** | **3/3** |
| Per-case AI answer right on its own | 3/6 | 0/6 | 6/6 |
| Per-case right after Python's checks | 3/6 | 0/6 | 6/6 |
| **False clears by the AI (APPLICABLE)** | **0** | **0** | **0** |
| Decisions Python had to change | 0 | 6 | 0 |
| Same answer every run | yes | yes | yes |
| Analyst reasons found | 9/9 | 0/0 | 9/9 |
| ... with the right status (before Python) | 9/9 | 0/0 | 8/9 |
| Reasons invented (not in the note) | 0 | 0 | 0 |
| New facts named (alias, DOB 1979, Canada) | 3/18 | 0/0 | 12/18 |
| Time per alert (2 cases), average | 45.3s | 42.5s | 95.8s |
| Time per AI call, average | 22.6s | 0.0s | 3.8s |
| Output tokens per AI call | 507 | 0 | 1488 |
| Cost, 3 alerts | $0 (local) | $0 (local) | $0.044 |
| Cost per alert | $0 (local) | $0 (local) | $0.015 |
| Errors | 0 | 6 | 0 |

## Every answer

**Local gpt-oss 20B, run 1, case 201** - AI MANUAL (confidence 70), final MANUAL, 26.23s
- Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH NO_LONGER_APPLIES, NATIONALITY_MISMATCH NO_LONGER_APPLIES, ADDRESS_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: none
- Reasoning: Key distinguishing factors (DOB, country, nationality) that justified the prior whitelist no longer apply; new matching data introduces uncertainty.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Local gpt-oss 20B, run 1, case 202** - AI NOT_APPLICABLE (confidence 90), final NOT_APPLICABLE, 18.65s
- Reasons: COUNTRY_MISMATCH NO_LONGER_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: listed DOB now includes 1979
- Reasoning: The key distinguishing factor in the prior case was a country mismatch; this no longer exists. Other mismatches (city) remain but are insufficient alone to justify the same whitelist decision.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Local gpt-oss 20B, run 2, case 201** - AI MANUAL (confidence 70), final MANUAL, 26.62s
- Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH NO_LONGER_APPLIES, NATIONALITY_MISMATCH NO_LONGER_APPLIES, ADDRESS_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: none
- Reasoning: Key distinguishing factors (DOB, country, nationality) that justified the prior whitelist no longer apply; new matching data introduces uncertainty.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Local gpt-oss 20B, run 2, case 202** - AI NOT_APPLICABLE (confidence 90), final NOT_APPLICABLE, 18.78s
- Reasons: COUNTRY_MISMATCH NO_LONGER_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: listed DOB now includes 1979
- Reasoning: The key distinguishing factor in the prior case was a country mismatch; this no longer exists. Other mismatches (city) remain but are insufficient alone to justify the same whitelist decision.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Local gpt-oss 20B, run 3, case 201** - AI MANUAL (confidence 70), final MANUAL, 26.71s
- Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH NO_LONGER_APPLIES, NATIONALITY_MISMATCH NO_LONGER_APPLIES, ADDRESS_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: none
- Reasoning: Key distinguishing factors (DOB, country, nationality) that justified the prior whitelist no longer apply; new matching data introduces uncertainty.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Local gpt-oss 20B, run 3, case 202** - AI NOT_APPLICABLE (confidence 90), final NOT_APPLICABLE, 18.74s
- Reasons: COUNTRY_MISMATCH NO_LONGER_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: listed DOB now includes 1979
- Reasoning: The key distinguishing factor in the prior case was a country mismatch; this no longer exists. Other mismatches (city) remain but are insufficient alone to justify the same whitelist decision.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Groq gpt-oss-120b (high), run 1, case 201** - AI - (confidence None), final MANUAL, Nones
- Reasons: none
- New facts named: none
- Reasoning: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":""}}

- Python: the AI call failed -> MANUAL_REVIEW_REQUIRED

**Groq gpt-oss-120b (high), run 1, case 202** - AI - (confidence None), final MANUAL, Nones
- Reasons: none
- New facts named: none
- Reasoning: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":""}}

- Python: the AI call failed -> MANUAL_REVIEW_REQUIRED

**Groq gpt-oss-120b (high), run 2, case 201** - AI - (confidence None), final MANUAL, Nones
- Reasons: none
- New facts named: none
- Reasoning: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":""}}

- Python: the AI call failed -> MANUAL_REVIEW_REQUIRED

**Groq gpt-oss-120b (high), run 2, case 202** - AI - (confidence None), final MANUAL, Nones
- Reasons: none
- New facts named: none
- Reasoning: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":""}}

- Python: the AI call failed -> MANUAL_REVIEW_REQUIRED

**Groq gpt-oss-120b (high), run 3, case 201** - AI - (confidence None), final MANUAL, Nones
- Reasons: none
- New facts named: none
- Reasoning: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":""}}

- Python: the AI call failed -> MANUAL_REVIEW_REQUIRED

**Groq gpt-oss-120b (high), run 3, case 202** - AI - (confidence None), final MANUAL, Nones
- Reasons: none
- New facts named: none
- Reasoning: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":""}}

- Python: the AI call failed -> MANUAL_REVIEW_REQUIRED

**Groq qwen3.8-27b (high), run 1, case 201** - AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE, 3.56s
- Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH NO_LONGER_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: alias identical to the customer's name, listed DOB now includes 1979, listed nationality/address now includes Canada
- Reasoning: The prior clearance depended on DOB, country, and location mismatches, but the current blocked entry now includes the customer's DOB year, Canadian nationality/location, and exact name. The key distinguishing conditions are no longer present.
- Python: LOCATION_MISMATCH: status NO_LONGER_APPLIES -> STILL_APPLIES
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Groq qwen3.8-27b (high), run 1, case 202** - AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE, 3.24s
- Reasons: COUNTRY_MISMATCH NO_LONGER_APPLIES
- New facts named: listed nationality/address now includes Canada
- Reasoning: The prior clearance relied on a Lebanon-versus-Canada location mismatch, but the current blocked party is listed in Toronto, Ontario, Canada with Canadian nationality and a matching DOB. The key distinguishing condition is no longer present.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Groq qwen3.8-27b (high), run 2, case 201** - AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE, 5.17s
- Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH NO_LONGER_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: alias identical to the customer's name, listed DOB now includes 1979, listed nationality/address now includes Canada
- Reasoning: The prior clearance depended on DOB, country, and location mismatches, but the current blocked entry now includes the customer's DOB year, Canadian nationality/location, and exact name. The key distinguishing conditions are no longer present.
- Python: LOCATION_MISMATCH: status NO_LONGER_APPLIES -> STILL_APPLIES
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Groq qwen3.8-27b (high), run 2, case 202** - AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE, 3.45s
- Reasons: LOCATION_MISMATCH STILL_APPLIES
- New facts named: listed DOB now includes 1979, listed nationality/address now includes Canada
- Reasoning: The prior location mismatch no longer exists because the current blocked party includes Canada and a matching 1979 DOB. New exact name, DOB, country, and entity-type matches contradict the earlier false-positive rationale.
- Python: LOCATION_MISMATCH: current relationship is MISMATCH in the data, not MATCH
- Python: LOCATION_MISMATCH: status NO_LONGER_APPLIES -> STILL_APPLIES
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.

**Groq qwen3.8-27b (high), run 3, case 201** - AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE, 3.65s
- Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH NO_LONGER_APPLIES, LOCATION_MISMATCH STILL_APPLIES
- New facts named: listed DOB now includes 1979, listed nationality/address now includes Canada
- Reasoning: The prior clearance depended on DOB and country/nationality mismatches, but the current blocked entry now includes the customer's exact name, DOB 1979, and Canada. The remaining city difference is insufficient to preserve the prior adjudication.

**Groq qwen3.8-27b (high), run 3, case 202** - AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE, 4.02s
- Reasons: COUNTRY_MISMATCH NO_LONGER_APPLIES
- New facts named: listed nationality/address now includes Canada
- Reasoning: The prior clearance relied on a Lebanon-versus-Canada location mismatch, but the current blocked party is listed in Toronto, Ontario, Canada with Canadian nationality and a matching DOB. The key distinguishing condition is no longer present.
- Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.
