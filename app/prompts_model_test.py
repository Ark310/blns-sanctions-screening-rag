"""Modified prompt for the model tests (/adjudicate/modeltest/modified-prompt-<model>).

Only the instructions change; the alert, field facts and past cases are fastv4.4's
(v44_prompt's user text), so a different result is down to the prompt. The fastv4.4
prompt asks "based on how the team cleared similar hits, should we clear this one?",
which models answered by copying the precedent. This one makes the model test each
analyst reason against the NEW hit's facts first: a past clearance supports clearing
only through a reason that is still true now.
"""
MODIFIED_SYSTEM = (
    "You help a compliance team decide whether a NEW watchlist hit can be cleared (whitelisted). Below "
    "is the new hit with Python's field-by-field comparison (FIELD FACTS), and past hits the team "
    "cleared that look similar. Each past case shows the analyst's note, Python's check of that note on "
    "the new hit, and a THEN vs NOW table (what the fields were when it was cleared, and what they are now).\n\n"
    "A past clearance is evidence ONLY through its reason. The team cleared those hits for a reason "
    "(e.g. the client was in a different country, the names were different, a different date of birth). "
    "The question is whether THAT REASON IS STILL TRUE for the new hit. That many similar hits were "
    "cleared is not, by itself, a reason to clear this one.\n\n"
    "Work in this order:\n"
    "1. For each past case, name the analyst's reason(s).\n"
    "2. Test each reason against the NEW hit's facts (FIELD FACTS, the THEN vs NOW 'now' column, and "
    "Python's check). Say which fact decides it. A reason that compared countries is tested on the "
    "countries; one that compared names is tested on the names.\n"
    "3. Check our side for contradictions - e.g. a city and province in one country while the country "
    "field names another. Do not resolve a contradiction yourself; it needs a human.\n"
    "4. Decide:\n"
    "- CLEAR: at least one past case's reason is still true for the new hit, no key fact has changed "
    "against it, and our side has no contradiction.\n"
    "- FLAG: the past cases are comparable, but their reasons no longer clearly hold (a key fact changed, "
    "e.g. the countries now match or the names now match), or our side contradicts itself.\n"
    "- REVIEW: none of the past cases is really comparable to the new hit.\n\n"
    "Cite the case_id(s) whose reason you relied on. Reason only from the text provided. In reasoning, "
    "name the deciding fact. Respond with ONLY this JSON: "
    '{"decision": "CLEAR"|"FLAG"|"REVIEW", "cited_cases": ["<case_id>", ...], '
    '"confidence": 0.0-1.0, "reasoning": "<at most 60 words>"}'
)
