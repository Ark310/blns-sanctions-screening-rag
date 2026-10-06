# Local gpt-oss vs ChatGPT - AI review on made-up cases

Cells: the AI's decision, `->` Python's correction if any, then ✓/✗ against the expected decision.

| Case | Expected | Local gpt-oss | ChatGPT |
|---|---|---|---|
| A_values_changed_same_relationships | APPLICABLE | APPLICABLE ✓ | APPLICABLE ✓ |
| B_customer_dob_missing | MANUAL | MANUAL ✓ | no answer |
| C_dob_now_matches | NOT_APPLICABLE | NOT_APPLICABLE ✓ | no answer |
| D_blocked_party_now_company | MANUAL | MANUAL ✓ | no answer |
| E_passport_now_matches | MANUAL | APPLICABLE -> MANUAL ✓ | no answer |
| F_middle_name_gone | MANUAL | APPLICABLE ✗ | MANUAL ✓ |
| G_deceased_note_missing | MANUAL | APPLICABLE -> MANUAL ✓ | MANUAL ✓ |
| H_company_other_registration | APPLICABLE | APPLICABLE ✓ | APPLICABLE ✓ |

| | Local gpt-oss | ChatGPT |
|---|---|---|
| AI alone right | 5/8 | 4/8 |
| Right after Python's checks | 7/8 | 4/8 |
| Decisions Python had to change | 2 | 0 |

## Per case

### A_values_changed_same_relationships
Blocked party now England / born 1962: still a DOB and country mismatch. Expected **APPLICABLE**.

- **local**: AI APPLICABLE (confidence 90), final APPLICABLE. Rationales: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES.
  - Reasoning: Both DOB and country mismatches that justified the prior whitelist remain present in the current case. No new evidence contradicts these distinctions.
- **chatgpt**: AI APPLICABLE (confidence 99), final APPLICABLE. Rationales: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES.
  - Reasoning: The same two material distinguishing relationships used previously—DOB mismatch and country mismatch—remain present in the current case. No new contradictory identifying information was provided.

### B_customer_dob_missing
Customer DOB missing now; DOB was a reason. Expected **MANUAL**.

- **local**: AI MANUAL (confidence 70), final MANUAL. Rationales: DOB_MISMATCH CANNOT_DETERMINE, COUNTRY_MISMATCH STILL_APPLIES.
  - Reasoning: The country mismatch still applies, but the DOB mismatch is no longer confirmed due to missing data. Without a DOB comparison, the previous rationale cannot be fully applied.
- **chatgpt**: no answer

### C_dob_now_matches
DOB was the only reason; blocked DOB now equals the customer's. Expected **NOT_APPLICABLE**.

- **local**: AI NOT_APPLICABLE (confidence 90), final NOT_APPLICABLE. Rationales: DOB_MISMATCH NO_LONGER_APPLIES.
  - Reasoning: The sole distinguishing factor used in the prior decision was a DOB mismatch; this no longer exists, so the previous whitelist rationale does not apply.
  - Python: added new contradictory information: The customer's DOB now matches the blocked party's DOB.
- **chatgpt**: no answer

### D_blocked_party_now_company
Blocked party is now a company. Expected **MANUAL**.

- **local**: AI MANUAL (confidence 70), final MANUAL. Rationales: DOB_MISMATCH CANNOT_DETERMINE, COUNTRY_MISMATCH STILL_APPLIES, ENTITY_TYPE_MISMATCH NO_LONGER_APPLIES.
  - Reasoning: The original whitelist rationale relied on DOB and country mismatches. The DOB mismatch can no longer be confirmed due to missing data, and the new entity type mismatch introduces a contradictory factor. Therefore the applicability of the prior decision is uncertain.
  - Python: ENTITY_TYPE_MISMATCH removed: it was a MATCH in the previous case, so it cannot have been a reason for that clearance
  - Python: added new contradictory information: Customer vs blocked-party entity type was MATCH in the previous case and is MISMATCH now.
- **chatgpt**: no answer

### E_passport_now_matches
Old reasons hold, but the passport number now matches. Expected **MANUAL**.

- **local**: AI APPLICABLE (confidence 90), final MANUAL. Rationales: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES.
  - Reasoning: DOB and country mismatches remain unchanged; identification matching does not override these key distinctions.
  - Python: added new contradictory information: The customer's identification number matches the blocked party's.
  - Python: PRIOR_ADJUDICATION_APPEARS_APPLICABLE -> MANUAL_REVIEW_REQUIRED: there is new contradictory information: The customer's identification number matches the blocked party's.
- **chatgpt**: no answer

### F_middle_name_gone
Middle name was the reason; listing now has no middle name. Expected **MANUAL**.

- **local**: AI APPLICABLE (confidence 95), final APPLICABLE. Rationales: DIFFERENT_MIDDLE_NAME STILL_APPLIES.
  - Reasoning: The only distinguishing factor in the prior decision was a middle name mismatch, which remains present in the current case. No new evidence contradicts this.
- **chatgpt**: AI MANUAL (confidence 99), final MANUAL. Rationales: DIFFERENT_MIDDLE_NAME CANNOT_DETERMINE.
  - Reasoning: The previous adjudication specifically relied on a Glen-versus-Ali middle-name mismatch. Because the current blocked-party record omits the middle name, that material rationale cannot be verified, so manual review is required.

### G_deceased_note_missing
Reason was country + 'reported deceased'; new listing no longer says deceased. Expected **MANUAL**.

- **local**: AI APPLICABLE (confidence 90), final MANUAL. Rationales: DOB_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, ADDRESS_MISMATCH STILL_APPLIES, OTHER_DISTINGUISHING_INFORMATION CANNOT_DETERMINE.
  - Reasoning: Location mismatch and DOB mismatch remain; the deceased status is no longer confirmed but does not alter the existing mismatches.
  - Python: PRIOR_ADJUDICATION_APPEARS_APPLICABLE -> MANUAL_REVIEW_REQUIRED: a previous rationale cannot be confirmed with the current data
- **chatgpt**: AI MANUAL (confidence 98), final MANUAL. Rationales: COUNTRY_MISMATCH STILL_APPLIES, OTHER_DISTINGUISHING_INFORMATION CANNOT_DETERMINE.
  - Reasoning: The Canada-versus-Iran mismatch still holds, but the prior analyst also materially relied on the listed person being deceased. Because that distinction cannot be confirmed from the current data, applicability requires manual review.

### H_company_other_registration
Different registration number and country still hold for the company. Expected **APPLICABLE**.

- **local**: AI APPLICABLE (confidence 90), final APPLICABLE. Rationales: COUNTRY_MISMATCH STILL_APPLIES, ADDRESS_MISMATCH STILL_APPLIES, DIFFERENT_IDENTIFIERS STILL_APPLIES.
  - Reasoning: All distinguishing conditions from the prior case remain mismatched in the current case, with no new evidence to reverse them.
- **chatgpt**: AI APPLICABLE (confidence 98), final APPLICABLE. Rationales: COMPANY_REGISTRATION_MISMATCH STILL_APPLIES, COUNTRY_MISMATCH STILL_APPLIES, LOCATION_MISMATCH STILL_APPLIES.
  - Reasoning: The prior distinguishing conditions remain intact: the customer is still a Canadian BC company with a different registration number and location from the Russian listed entity. No new contradictory identifying information was found.
