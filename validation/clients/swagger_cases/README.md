# 10 Swagger test cases

Open http://127.0.0.1:8000/docs, pick **POST /match/local** (or /match/groq), click **Try it out**, paste the whole content of a `caseNN.json` file into the request body and click **Execute**.

| Case | File | Client | What it tests | Expected result | Why |
|---|---|---|---|---|---|
| 1 | case01.json | 1 | Exact repeat of a whitelisted alert under a new alert ID | CLEAR (exact_repeat_whitelisted) | Same client, Screened_Fields, Screened_Values and Matched_Details. |
| 2 | case02.json | 2 | Exact repeat of a whitelisted alert under a new alert ID | CLEAR (exact_repeat_whitelisted) | Same client, Screened_Fields, Screened_Values and Matched_Details. |
| 3 | case03.json | 3 | Weak match: customer and listing clearly differ | CLEAR (score_below_threshold) | Match score well below 0.80, so Python clears it without the AI. |
| 4 | case04.json | 1 | Whitelisted customer hits the same listing from another city | CLEAR (prior_adjudication_applicable) | The analyst's reason - the names differ - still holds. |
| 5 | case05.json | 3 | A large bank whitelisted before, now from another city | CLEAR (prior_adjudication_applicable) | The analyst's reason - it is a large bank - still holds. |
| 6 | case06.json | 2 | Whitelisted for a location mismatch - the customer is now in the listed country and city | FLAG (prior_adjudication_not_applicable) - REVIEW also acceptable | The location reason no longer holds: customer and listing are now both in Italy. |
| 7 | case07.json | 2 | A client-3 whitelisted alert sent as client 2 | REVIEW (no_similar_whitelisted) | Client 2 may not use client 3's whitelist; as client 3 it would be an exact repeat. |
| 8 | case08.json | 1 | 'Entity Details NOT AVAILABLE' - exact repeat of a whitelisted alert | CLEAR (exact_repeat_whitelisted) | Nothing to compare, but it is identical to a whitelisted alert. |
| 9 | case09.json | 1 | 'Entity Details NOT AVAILABLE' - customer details changed | REVIEW (no_listing_details) | Nothing to compare and not an exact repeat, so a human reviews. |
| 10 | case10.json | (none) | Request without a ClientID | HTTP 400 {error_code: MISSING_CLIENT_ID} | ClientID is required: whitelist records are only matched within the same client. |
