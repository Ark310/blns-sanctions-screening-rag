"""Deterministic field-level comparison trace for /adjudicate/fast.

Pure functions: no LLM, no network, no I/O. Every value in the emitted trace is
computed here, so an auditor can reproduce it from the request alone. The LLM
consumes this as ground truth rather than inventing field agreement.

WHY THIS DOES NOT REUSE app/blocking.py OR ingest/parse.py
----------------------------------------------------------
Both are shared with /adjudicate and /adjudicate/hybrid, which must stay
byte-for-byte unchanged. Two defects therefore had to be fixed *here* instead of
at the source:

  1. Dotted company suffixes. blocking._tokens splits "S.A." into {s, a}, so
     "Globex Imports SA" vs "Globex Imports, S.A." reads as a company-vs-person
     conflict. canonical_tokens folds them to {sa}.
  2. Delimiters. ingest.parse_search_fields splits values on comma only; when the
     field-name count does not match it silently drops every per-field key and
     returns raw alone. _align_search_fields accepts pipe or comma and, when
     alignment is impossible, says so in the trace instead of failing quietly.

The cost is a second normalization implementation. The benefit is that /fast can
be corrected without touching the other two endpoints. Those endpoints keep both
defects; fixing them there is a separate, opt-in change.
"""
import re
import unicodedata

from ingest.parse import normalize_text
from models.adjudication import (
    COMPARISON_FIELDS, BlockingCheckRow, CaseInput, ComparisonRow,
    ComparisonTrace, ParsedCase,
)

UNKNOWN = "unknown"

_COMPANY_MARKERS = {
    # legal-form suffixes
    "inc", "ltd", "llc", "sa", "gmbh", "corp", "corporation", "limited",
    "company", "co", "plc", "group", "holdings", "trading", "enterprises",
    "nv", "spa", "ag", "bv", "sarl", "pty", "incorporated", "llp", "lp",
    # financial-institution words: without these, "THE BANK OF PORT AURORA"
    # reads as an individual and every subsidiary match raises a false
    # entity_type_conflict that the model then cites as grounds to clear.
    "bank", "banking", "bancorp", "trust", "capital", "financial", "finance",
    "savings", "insurance", "assurance", "securities", "asset", "assets",
    "investment", "investments", "partners", "ventures", "fund", "funds",
}

# Runs of single letters joined by periods -- "s.a.", "n.v.", "l.l.c." -- are one
# token, not several. Applied before the generic non-alphanumeric split.
_DOTTED_ACRONYM = re.compile(r"\b(?:[a-z]\.){2,}")

# Screened field-name -> canonical comparison row. Matched by substring so
# "Beneficiary Name" and "Full Name" both land on "name". Order matters: the
# first hit wins, so "address.country" must be tested before "address".
_FIELD_ALIASES = (
    ("dob", "dob"), ("date of birth", "dob"), ("birth", "dob"),
    ("country", "address.country"), ("nationality", "address.country"),
    ("city", "address.city"), ("town", "address.city"),
    ("state", "address.state"), ("province", "address.state"),
    ("address", "address"), ("street", "address"),
    ("alias", "alias"), ("aka", "alias"), ("also known", "alias"),
    ("reference", "id"), ("identifier", "id"), ("passport", "id"),
    ("id number", "id"), ("national id", "id"),
    ("name", "name"),
)

# Relative importance of each field, summing to 1.0. City and street carry real
# weight now that they are extracted from the listing: for common personal names
# they are often the only thing distinguishing two different people, which is
# exactly the "different David Hale" case.
_WEIGHTS = {
    "name": 0.35,
    "address.country": 0.15,
    "address.city": 0.15,
    "dob": 0.15,
    "address": 0.05,
    "address.state": 0.05,
    "alias": 0.05,
    "id": 0.05,
}

# ingest.parse_listing only recognises fields terminated by 2+ spaces, so a listing
# written as "... Country: Costa Rica." yields countries=[] even though the value is
# right there. These re-extract the fields /fast compares, accepting a period, a
# newline, 2+ spaces, or end-of-string as the terminator. Used only as a fallback
# when parse_listing found nothing, so the production 2+ space format is unaffected.
_TOLERANT = {
    "countries": re.compile(r"Country\s*:\s*(.+?)(?:\s{2,}|\.\s|\.$|\n|$)", re.IGNORECASE),
    "akas": re.compile(r"(?:AKA|Also Known As|Full)\s*:\s*(.+?)(?:\s{2,}|\.\s|\.$|\n|$)",
                       re.IGNORECASE),
    "reference_no": re.compile(r"Reference No\.?\s*:\s*([0-9]+)", re.IGNORECASE),
    # The listing's "Address Information" block. parse_listing reads none of it,
    # so a screened city of "london" was compared against "unknown" instead of
    # against "KINGSTON UPON HULL" -- turning a decisive MISMATCH into a row that
    # was excluded from the score entirely.
    "city": re.compile(r"City\s*:\s*(.+?)(?:\s{2,}|\.\s|\.$|\n|$)", re.IGNORECASE),
    "state": re.compile(r"(?:State|Province)\s*:\s*(.+?)(?:\s{2,}|\.\s|\.$|\n|$)", re.IGNORECASE),
    "street": re.compile(r"Street\s*\d*\s*:\s*(.+?)(?:\s{2,}|\.\s|\.$|\n|$)", re.IGNORECASE),
}

_RULES = {
    "name": ("token_set_similarity", "token_set_ratio"),
    "dob": ("date_compare_full", "exact_string"),
    "address": ("token_set_similarity", "token_set_ratio"),
    "address.city": ("exact_string", "exact_string"),
    "address.state": ("exact_string", "exact_string"),
    "address.country": ("country_map", "exact_string"),
    "id": ("id_exact", "numeric_clean_compare"),
    "alias": ("token_set_similarity", "token_set_ratio"),
    "other": ("not_applicable", "not_applicable"),
}


def _fold_diacritics(text: str) -> str:
    """Bermúdez -> Bermudez. The token split below treats any non-ASCII letter as
    a delimiter, so without this 'Bermúdez' becomes {fern, ndez} and scores 0.25
    against 'Bermudez' -- under-scoring every accented name in the corpus."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def canonical_tokens(text: str | None) -> set[str]:
    """Lowercase token set, diacritics folded and dotted acronyms merged."""
    folded = _fold_diacritics(text or "").lower()
    lowered = _DOTTED_ACRONYM.sub(lambda m: m.group(0).replace(".", ""), folded)
    return {t for t in re.split(r"[^a-z0-9]+", lowered) if t}


def token_set_ratio(a: str | None, b: str | None) -> float:
    """Jaccard overlap of canonical token sets. 1.0 = same tokens, 0.0 = disjoint."""
    ta, tb = canonical_tokens(a), canonical_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _looks_company(text: str | None) -> bool:
    return bool(canonical_tokens(text) & _COMPANY_MARKERS)


def _align_search_fields(case: CaseInput) -> tuple[dict, str | None]:
    """Map screened field names to values, accepting pipe or comma delimiters.

    Returns (mapping, misalignment_note). The note is non-None when the counts
    cannot be reconciled, which the caller surfaces in the 'other' row.
    """
    names = [normalize_text(n) for n in (case.search_fields or "").split(",") if n.strip()]
    raw = case.search_fields_value or ""
    delimiter = "|" if "|" in raw else ","
    values = [normalize_text(v) for v in raw.split(delimiter) if normalize_text(v)]

    if not names or not values:
        return {}, None
    if len(names) != len(values):
        return {}, (f"{len(names)} field name(s) but {len(values)} value(s) "
                    f"(delimiter '{delimiter}'); values could not be aligned to fields.")

    mapping: dict[str, str] = {}
    for name, value in zip(names, values):
        lowered = name.lower()
        canonical = next((c for key, c in _FIELD_ALIASES if key in lowered), "other")
        mapping.setdefault(canonical, value)
    return mapping, None


def _tolerant(raw: str, key: str) -> list[str]:
    """Re-extract a listing field, accepting period/newline/EOL terminators."""
    seen: list[str] = []
    for hit in _TOLERANT[key].findall(raw or ""):
        value = normalize_text(hit).rstrip(".").strip()
        if value and value not in seen:
            seen.append(value)
    return seen


def _candidates(parsed: ParsedCase, raw_listing: str = "") -> dict[str, str]:
    """Values available on the listed-entity side, from the parsed listing.

    raw_listing must be the ORIGINAL xml_listing, not parsed.listing["raw"]:
    normalize_text collapses runs of whitespace, destroying the 2+ space field
    separators the tolerant patterns rely on.
    """
    listing = parsed.listing
    raw = raw_listing or listing.get("raw") or ""
    out: dict[str, str] = {}

    names = ", ".join(parsed.matched_names) or (listing.get("listed_name") or "")
    if names:
        out["name"] = names

    akas = listing.get("akas") or _tolerant(raw, "akas")
    # A "Full:"/"AKA:" hit that merely repeats the listed name is not an alias.
    akas = [a for a in akas if canonical_tokens(a) != canonical_tokens(names)] or akas
    if akas:
        out["alias"] = ", ".join(akas)

    countries = listing.get("countries") or _tolerant(raw, "countries")
    if countries:
        out["address.country"] = ", ".join(countries)

    for field, key in (("address.city", "city"), ("address.state", "state"),
                       ("address", "street")):
        values = _tolerant(raw, key)
        if values:
            out[field] = ", ".join(values)

    if listing.get("dob"):
        out["dob"] = listing["dob"]

    reference = listing.get("reference_no") or next(iter(_tolerant(raw, "reference_no")), "")
    if reference:
        out["id"] = reference
    return out


def _compare(field: str, raw_in: str, raw_cand: str) -> tuple[str, float, str]:
    """Return (result, similarity 0..1, notes) for one field pair."""
    if not raw_in or not raw_cand:
        missing = "both sides" if not raw_in and not raw_cand else ("screened side" if not raw_in else "listing side")
        return UNKNOWN, 0.0, f"No value on the {missing}; not compared."

    if field in ("name", "alias", "address"):
        ratio = token_set_ratio(raw_in, raw_cand)
        if ratio == 1.0:
            return "exact", 1.0, "All tokens shared after canonicalization."
        if ratio > 0.0:
            shared = ", ".join(sorted(canonical_tokens(raw_in) & canonical_tokens(raw_cand)))
            return "partial", ratio, f"Partial token overlap ({ratio:.2f}): {shared}."
        return "mismatch", 0.0, "No shared tokens."

    if field == "id":
        a, b = re.sub(r"\D", "", raw_in), re.sub(r"\D", "", raw_cand)
        if not a or not b:
            return UNKNOWN, 0.0, "No numeric identifier on one side; not compared."
        return ("exact", 1.0, "Identifiers match.") if a == b else ("mismatch", 0.0, "Identifiers differ.")

    # dob, address.city, address.state, address.country -> normalized exact string
    a, b = raw_in.strip().lower(), raw_cand.strip().lower()
    if field == "address.country":
        listed = {c.strip().lower() for c in raw_cand.split(",") if c.strip()}
        if a in listed:
            return "exact", 1.0, f"Country overlap confirmed ({raw_in})."
        return "mismatch", 0.0, f"No country overlap (screened: {raw_in}; listing: {raw_cand})."
    return ("exact", 1.0, "Values match.") if a == b else ("mismatch", 0.0, "Values differ.")


def _row(field: str, raw_in: str, raw_cand: str, extra_note: str = "") -> ComparisonRow:
    result, similarity, notes = _compare(field, raw_in, raw_cand)
    rule, method = _RULES[field]
    return ComparisonRow(
        field=field,
        input_value=raw_in or UNKNOWN,
        candidate_value=raw_cand or UNKNOWN,
        normalized_input=" ".join(sorted(canonical_tokens(raw_in))) or UNKNOWN,
        normalized_candidate=" ".join(sorted(canonical_tokens(raw_cand))) or UNKNOWN,
        rule_applied=rule,
        method=method if result != UNKNOWN else "not_applicable",
        result=result,
        score_contribution=round(similarity * _WEIGHTS.get(field, 0.0), 4),
        notes=(extra_note + " " + notes).strip() if extra_note else notes,
    )


def _blocking_checks(rows: dict[str, ComparisonRow], screened_name: str,
                     listed_name: str) -> list[BlockingCheckRow]:
    country, dob = rows["address.country"], rows["dob"]
    name = rows["name"]

    if country.result == UNKNOWN:
        country_check = ("unknown", country.notes)
    elif country.result == "exact":
        country_check = ("pass", country.notes)
    else:
        country_check = ("fail", country.notes)

    if not screened_name or not listed_name:
        entity_check = ("unknown", "Name missing on one side; entity type not determined.")
    elif _looks_company(screened_name) != _looks_company(listed_name):
        kinds = ("company", "individual") if _looks_company(screened_name) else ("individual", "company")
        entity_check = ("fail", f"Screened party looks like a {kinds[0]} but listed entity looks like a {kinds[1]}.")
    else:
        entity_check = ("pass", "Entity types are consistent.")

    if dob.result == UNKNOWN:
        dob_check = ("unknown", dob.notes)
    elif dob.result == "exact":
        dob_check = ("pass", "Dates of birth match.")
    else:
        dob_check = ("fail", f"Date of birth conflict (screened: {dob.input_value}; listing: {dob.candidate_value}).")

    if name.result == UNKNOWN:
        name_check = ("unknown", name.notes)
    elif name.result == "mismatch":
        name_check = ("fail", "No shared name tokens.")
    else:
        name_check = ("pass", name.notes)

    specs = [
        ("country_overlap", "Country Overlap", country_check),
        ("entity_type_conflict", "Entity Type Conflict", entity_check),
        ("dob_conflict", "DOB Conflict", dob_check),
        ("name_overlap", "Name Overlap", name_check),
    ]
    return [BlockingCheckRow(check=c, display_name=d, result=r, notes=n) for c, d, (r, n) in specs]


def build_comparison_trace(case: CaseInput, parsed: ParsedCase) -> ComparisonTrace:
    """Deterministic trace for one alert. Pure: same input -> same output."""
    aligned, misalignment = _align_search_fields(case)
    candidates = _candidates(parsed, case.xml_listing or "")

    # Without usable per-field alignment the whole screened blob is all we have;
    # use it for the name row so a name comparison is still possible.
    screened_name = aligned.get("name") or (parsed.search.get("raw", "") if not aligned else "")
    listed_name = candidates.get("name", "")

    rows: dict[str, ComparisonRow] = {}
    for field in COMPARISON_FIELDS:
        if field == "other":
            continue
        raw_in = screened_name if field == "name" else aligned.get(field, "")
        # An alias on the listing side is an alternate name for the same party, so
        # it is compared against the screened name -- but only when the listing
        # actually has aliases. Otherwise this would invent an input_value for a
        # row that has nothing to compare against.
        if field == "alias" and not raw_in and candidates.get("alias"):
            raw_in = screened_name
        rows[field] = _row(field, raw_in, candidates.get(field, ""))

    leftover = {k: v for k, v in aligned.items() if k not in COMPARISON_FIELDS or k == "other"}
    note = misalignment or (f"Unmapped screened fields: {', '.join(sorted(leftover))}." if leftover else "")
    rows["other"] = _row("other", "", "", extra_note=note)

    # Drop rows with no value on either side: nothing was compared, so they carry
    # no information. The 'other' row survives only when it holds a warning.
    comparisons = [
        rows[f] for f in COMPARISON_FIELDS
        if (rows[f].input_value != UNKNOWN or rows[f].candidate_value != UNKNOWN)
        or (f == "other" and note)
    ]

    # Normalise by the weight that was actually comparable. A field the listing
    # never carried contributes nothing to EITHER side of the ratio -- otherwise
    # "no data" would be scored identically to "the values disagreed", and an
    # exact match on the one available field would cap out at that field's weight.
    achievable = sum(_WEIGHTS[r.field] for r in comparisons
                     if r.field in _WEIGHTS and r.result != UNKNOWN)
    earned = sum(r.score_contribution for r in comparisons)
    total_weight = sum(_WEIGHTS.values())

    # Rescale each row by the same denominator so the rows visibly add up to the
    # headline score. Leaving them raw made the trace self-contradictory: rows
    # showing 0.45 under a deterministic_score of 1.00 read as fabricated.
    if achievable:
        for row in comparisons:
            row.score_contribution = round(row.score_contribution / achievable, 4)

    return ComparisonTrace(
        blocking_checks=_blocking_checks(rows, screened_name, listed_name),
        comparisons=comparisons,
        deterministic_score=round(earned / achievable, 4) if achievable else 0.0,
        evidence_coverage=round(achievable / total_weight, 4),
    )


# Verdicts that mean an analyst previously treated this entity as a real hit.
_POSITIVE_VERDICTS = {"likely_match", "pep"}

# Token overlap required before two screened parties are treated as the same
# entity. Deliberately strict: this gate overrides the model's decision, so a
# false trigger is worse than a miss. Vector distance is NOT used -- measured on
# this corpus, same-entity and unrelated distances overlap (0.42 vs 0.52), so a
# distance cutoff cannot separate them reliably.
_SAME_ENTITY_RATIO = 0.9

_SCREENED_RE = re.compile(r"Screened party:\s*(.+?)(?:\.\s|\.$|$)", re.IGNORECASE)


def screened_party_of(document: str) -> str:
    """Pull the screened-party string out of a stored precedent document."""
    m = _SCREENED_RE.search(document or "")
    return m.group(1).strip() if m else ""


def _containment(a: str, b: str) -> float:
    """Share of the SHORTER token set found in the longer one.

    Entity identity needs containment, not Jaccard: a screened party arrives as
    "ACME CORP, COSTA RICA" while the stored precedent may hold only "ACME CORP".
    Jaccard scores that 0.5 and misses the match; containment scores it 1.0.
    """
    ta, tb = canonical_tokens(a), canonical_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def same_entity_precedents(screened_name: str, retrieved) -> list:
    """Retrieved cases whose SCREENED PARTY is this same entity, whatever the
    analyst concluded. Surfaced so a re-screen of an already-adjudicated entity
    is never presented to the analyst as if it were novel."""
    if not screened_name:
        return []
    out = []
    for r in retrieved or []:
        # Compare against the first comma-segment (the name) as well as the whole
        # screened string, since stored documents append address components.
        past = screened_party_of(r.document)
        if not past:
            continue
        # Require a real overlap, not a single incidental token: a two-token
        # minimum stops "SMITH" alone from matching every Smith in the corpus.
        shared = canonical_tokens(screened_name) & canonical_tokens(past)
        candidates = [past, past.split(",")[0]]
        if len(shared) >= 2 and any(
            _containment(screened_name, c) >= _SAME_ENTITY_RATIO for c in candidates if c
        ):
            out.append(r)
    return out


def contradicting_precedents(screened_name: str, retrieved) -> list:
    """Same-entity precedents an analyst previously judged a REAL match. Their
    existence means an auto-CLEAR would silently reverse a human decision, so the
    caller escalates to REVIEW instead."""
    return [r for r in same_entity_precedents(screened_name, retrieved)
            if (r.metadata or {}).get("verdict", "") in _POSITIVE_VERDICTS]


def format_prior_history(precedents) -> str:
    """One sentence naming prior adjudications of this same entity, for the
    analyst-facing rationale. Empty when the entity is new to the corpus."""
    if not precedents:
        return ""
    parts = ", ".join(
        f"case {r.id} ({(r.metadata or {}).get('verdict', 'unknown')})" for r in precedents
    )
    return (f"NOTE: this entity already appears in the adjudication history — {parts}. "
            "Confirm the current decision is consistent with that prior outcome.")


def format_comparison_trace(trace: ComparisonTrace) -> str:
    """Render the trace for prompt injection as ground truth the LLM must not contradict."""
    checks = "\n".join(
        f"- {c.display_name}: {c.result.upper()} — {c.notes}" for c in trace.blocking_checks
    )
    rows = "\n".join(
        f"- {r.field}: {r.result.upper()} | screened={r.input_value!r} | listed={r.candidate_value!r} — {r.notes}"
        for r in trace.comparisons
    )
    return (
        "Deterministic comparison trace (computed from the alert, NOT your inference).\n"
        "Treat these as facts. A field marked UNKNOWN was not verifiable — you must NOT\n"
        "claim agreement or disagreement on it.\n\n"
        f"Blocking checks:\n{checks}\n\n"
        f"Field comparisons:\n{rows}\n\n"
        f"Deterministic match score: {trace.deterministic_score:.2f} (0..1)"
    )
