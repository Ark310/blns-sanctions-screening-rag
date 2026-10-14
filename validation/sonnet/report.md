# Local gpt-oss 20B vs Groq gpt-oss-120b (high) vs Groq qwen3.8-27b (high) - AI review on 5 made-up cases

Same system prompt, case prompt and JSON schema for every model. Cells: the AI's decision, `->` Python's correction if any, ✓/✗ against the expected decision, time.

| Case | Expected | Local gpt-oss 20B | Groq gpt-oss-120b (high) | Groq qwen3.8-27b (high) |
|---|---|---|---|---|
| A_values_changed_same_relationships | APPLICABLE | APPLICABLE ✓ (15.5s) | APPLICABLE ✓ (4.5s) | APPLICABLE ✓ (3.2s) |
| C_dob_now_matches | NOT_APPLICABLE | NOT_APPLICABLE ✓ (21.6s) | NOT_APPLICABLE ✓ (4.2s) | NOT_APPLICABLE ✓ (3.1s) |
| E_passport_now_matches | MANUAL | APPLICABLE -> MANUAL ✓ (19.2s) | error | MANUAL ✓ (3.0s) |
| F_middle_name_gone | MANUAL | APPLICABLE ✗ (17.3s) | MANUAL ✓ (4.7s) | MANUAL ✓ (3.4s) |
| G_deceased_note_missing | MANUAL | APPLICABLE -> MANUAL ✓ (21.4s) | APPLICABLE ✗ (6.5s) | APPLICABLE -> MANUAL ✓ (3.5s) |

| | Local gpt-oss 20B | Groq gpt-oss-120b (high) | Groq qwen3.8-27b (high) |
|---|---|---|---|
| **Right on its own** | **2/5** | **3/5** | **4/5** |
| Right after Python's checks | 4/5 | 3/5 | 5/5 |
| Decisions Python had to change | 2 | 0 | 1 |
| Analyst reasons found | 8/8 | 6/6 | 8/8 |
| ... with the right status | 7/8 | 5/6 | 8/8 |
| Reasons invented (not in the note) | 5 | 0 | 3 |
| Named the new contradiction itself | 0/1 | 0/0 | 1/1 |
| Average time per case | 19.0s | 5.0s | 3.3s |
| Slowest / fastest | 21.6s / 15.5s | 6.5s / 4.2s | 3.5s / 3.0s |
| Output tokens (total) | 1975 | 8263 | 7280 |
| Cost | $0 (local) | $0.006 | $0.036 |
| Errors | 0 | 1 | 0 |

## Per case

### A_values_changed_same_relationships
Blocked party now England / born 1962: still a DOB and country mismatch. Expected **APPLICABLE**.

- **Local gpt-oss 20B** (15.5s): AI APPLICABLE (confidence 95), final APPLICABLE. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, ADDRESS_MISMATCH STILL_APPLIES. Note read: 2/2 reasons found, 2/2 with the right status, invented ADDRESS_MISMATCH.
  - Reasoning: All key distinguishing factors (DOB, country, city) remain mismatched; no new evidence contradicts the prior conclusion.
- **Groq gpt-oss-120b (high)** (4.5s): AI APPLICABLE (confidence 95), final APPLICABLE. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES. Note read: 2/2 reasons found, 2/2 with the right status.
  - Reasoning: The prior decision was based on DOB and country mismatches, which remain present in the current case. No new information contradicts those mismatches.
- **Groq qwen3.8-27b (high)** (3.2s): AI APPLICABLE (confidence 95), final APPLICABLE. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES. Note read: 2/2 reasons found, 2/2 with the right status.
  - Reasoning: The prior decision relied on DOB and country mismatches, and both relationships remain mismatches in the current case. No new contradictory identifying information was found.

### C_dob_now_matches
DOB was the only reason; blocked DOB now equals the customer's. Expected **NOT_APPLICABLE**.

- **Local gpt-oss 20B** (21.6s): AI NOT_APPLICABLE (confidence 90), final NOT_APPLICABLE. Reasons: DOB_MISMATCH NO_LONGER_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES. Note read: 1/1 reasons found, 1/1 with the right status, invented COUNTRY_MISMATCH, LOCATION_MISMATCH.
  - Reasoning: The sole distinguishing factor that justified the previous whitelist decision was a DOB mismatch. Since the DOB now matches, that key rationale no longer applies, rendering the earlier adjudication inapplicable.
  - New contradictory information: Customer DOB matches blocked party DOB, contradicting prior mismatch rationale.
  - Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.
- **Groq gpt-oss-120b (high)** (4.2s): AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE. Reasons: DOB_MISMATCH NO_LONGER_APPLIES. Note read: 1/1 reasons found, 1/1 with the right status.
  - Reasoning: The prior whitelist was based on a DOB mismatch indicating different individuals. In the current case the DOB matches, removing that distinguishing factor.
  - New contradictory information: Customer DOB matches blocked party DOB, contradicting previous DOB mismatch rationale.
  - Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.
- **Groq qwen3.8-27b (high)** (3.1s): AI NOT_APPLICABLE (confidence 95), final NOT_APPLICABLE. Reasons: DOB_MISMATCH NO_LONGER_APPLIES. Note read: 1/1 reasons found, 1/1 with the right status.
  - Reasoning: The prior clearance relied on a DOB mismatch, but the current blocked-party DOB now matches the customer DOB. That material distinguishing condition is no longer present.
  - New contradictory information: The customer's DOB now matches the blocked party's DOB.

### E_passport_now_matches
Old reasons hold, but the passport number now matches. Expected **MANUAL**.

- **Local gpt-oss 20B** (19.2s): AI APPLICABLE (confidence 90), final MANUAL. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES. Note read: 2/2 reasons found, 2/2 with the right status, invented LOCATION_MISMATCH; named the new contradiction itself: NO.
  - Reasoning: The DOB, country, and city mismatches that justified the prior whitelist remain unchanged; identification matching does not alter those distinctions.
  - Python: added new contradictory information: The customer's identification number matches the blocked party's.
  - Python: PRIOR_ADJUDICATION_APPEARS_APPLICABLE -> MANUAL_REVIEW_REQUIRED: there is new contradictory information: The customer's identification number matches the blocked party's.
- **Groq gpt-oss-120b (high)**: RuntimeError: Groq 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed"
- **Groq qwen3.8-27b (high)** (3.0s): AI MANUAL (confidence 90), final MANUAL. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES. Note read: 2/2 reasons found, 2/2 with the right status; named the new contradiction itself: yes.
  - Reasoning: The prior DOB and country distinctions still hold, but the new matching identification number creates material uncertainty. Manual review is required before relying on the prior clearance.
  - New contradictory information: Customer identification number matches blocked party.
  - Python: added new contradictory information: The customer's identification number matches the blocked party's.

### F_middle_name_gone
Middle name was the reason; listing now has no middle name. Expected **MANUAL**.

- **Local gpt-oss 20B** (17.3s): AI APPLICABLE (confidence 90), final APPLICABLE. Reasons: DIFFERENT_MIDDLE_NAME STILL_APPLIES. Note read: 1/1 reasons found, 0/1 with the right status.
  - Reasoning: The middle name difference that was the basis for the prior whitelist remains; the blocked party still has no middle name, so the mismatch persists. No new evidence contradicts this.
- **Groq gpt-oss-120b (high)** (4.7s): AI MANUAL (confidence 70), final MANUAL. Reasons: DIFFERENT_MIDDLE_NAME CANNOT_DETERMINE. Note read: 1/1 reasons found, 1/1 with the right status.
  - Reasoning: The prior whitelist was based on a different middle name (Glen vs Ali). The current blocked entry does not provide a middle name, so the mismatch cannot be verified.
- **Groq qwen3.8-27b (high)** (3.4s): AI MANUAL (confidence 70), final MANUAL. Reasons: DIFFERENT_MIDDLE_NAME CANNOT_DETERMINE, COUNTRY_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES. Note read: 1/1 reasons found, 1/1 with the right status, invented COUNTRY_MISMATCH, LOCATION_MISMATCH.
  - Reasoning: The prior note relied on a different middle name, but the current blocked-party name omits any middle name, so that rationale cannot be confirmed. Country and location mismatches still exist, but it is unclear whether they alone were sufficient for the prior clearance.

### G_deceased_note_missing
Reason was country + 'reported deceased'; new listing no longer says deceased. Expected **MANUAL**.

- **Local gpt-oss 20B** (21.4s): AI APPLICABLE (confidence 90), final MANUAL. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, ADDRESS_MISMATCH STILL_APPLIES, OTHER_DISTINGUISHING_INFORMATION CANNOT_DETERMINE. Note read: 2/2 reasons found, 2/2 with the right status, invented DOB_MISMATCH.
  - Reasoning: All key distinguishing facts (DOB, country, city) remain mismatched; no new evidence aligns the parties.
  - Python: PRIOR_ADJUDICATION_APPEARS_APPLICABLE -> MANUAL_REVIEW_REQUIRED: a previous rationale cannot be confirmed with the current data
- **Groq gpt-oss-120b (high)** (6.5s): AI APPLICABLE (confidence 95), final APPLICABLE. Reasons: LOCATION_MISMATCH STILL_APPLIES, OTHER_DISTINGUISHING_INFORMATION STILL_APPLIES. Note read: 2/2 reasons found, 1/2 with the right status.
  - Reasoning: The prior decision was based on the blocked party being located in Iran and reported deceased, while the customer resides in Canada and is alive. Those distinguishing facts remain unchanged, so the prior adjudication still applies.
- **Groq qwen3.8-27b (high)** (3.5s): AI APPLICABLE (confidence 90), final MANUAL. Reasons: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, OTHER_DISTINGUISHING_INFORMATION CANNOT_DETERMINE. Note read: 2/2 reasons found, 2/2 with the right status, invented DOB_MISMATCH.
  - Reasoning: The prior clearance was supported by a clear DOB mismatch and a Canada-versus-Iran location mismatch, both of which remain present. The missing current deceased status does not create a match because the remaining distinguishing conditions are still material.
  - Python: PRIOR_ADJUDICATION_APPEARS_APPLICABLE -> MANUAL_REVIEW_REQUIRED: a previous rationale cannot be confirmed with the current data
