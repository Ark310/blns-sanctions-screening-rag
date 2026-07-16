import re

from models.adjudication import BlockingCheck, BlockingResult, ParsedCase

_COMPANY_MARKERS = {
    "inc", "ltd", "llc", "sa", "gmbh", "corp", "corporation", "limited",
    "company", "co", "plc", "group", "holdings", "trading", "enterprises",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t}


def _looks_company(text: str) -> bool:
    return bool(_tokens(text) & _COMPANY_MARKERS)


def _search_country(search: dict) -> str:
    for k, v in search.items():
        if "country" in k.lower() and str(v).strip():
            return str(v).strip().lower()
    return ""


def _check_entity_type(parsed: ParsedCase) -> BlockingCheck:
    screened = parsed.search.get("raw", "")
    listed = " ".join(parsed.matched_names)
    s_co, l_co = _looks_company(screened), _looks_company(listed)
    if s_co != l_co and (screened and listed):
        kind = ("company", "individual") if s_co else ("individual", "company")
        return BlockingCheck(name="entity_type", result="fail",
                             detail=f"Screened party looks like a {kind[0]} but listed entity looks like a {kind[1]}.")
    return BlockingCheck(name="entity_type", result="pass" if (screened and listed) else "unknown",
                         detail="Entity types are consistent or indeterminate.")


def _check_country(parsed: ParsedCase) -> BlockingCheck:
    s_country = _search_country(parsed.search)
    l_countries = {c.lower() for c in (parsed.listing.get("countries") or [])}
    if not s_country or not l_countries:
        return BlockingCheck(name="country_consistency", result="unknown",
                             detail="Country missing on one or both sides; no comparison.")
    if s_country in l_countries:
        return BlockingCheck(name="country_consistency", result="pass",
                             detail=f"Country overlap confirmed ({s_country}).")
    return BlockingCheck(name="country_consistency", result="fail",
                         detail=f"No country overlap (screened: {s_country}; listing: {', '.join(sorted(l_countries))}).")


def _check_name_overlap(parsed: ParsedCase) -> BlockingCheck:
    s = _tokens(parsed.search.get("raw", ""))
    l = _tokens(" ".join(parsed.matched_names))
    if not s or not l:
        return BlockingCheck(name="name_overlap", result="unknown", detail="Name missing on one side.")
    shared = s & l
    ratio = len(shared) / max(1, min(len(s), len(l)))
    if not shared:
        return BlockingCheck(name="name_overlap", result="fail", detail="No shared name tokens.")
    if ratio >= 0.5:
        return BlockingCheck(name="name_overlap", result="pass",
                             detail=f"Shared name tokens: {', '.join(sorted(shared))}.")
    return BlockingCheck(name="name_overlap", result="unknown",
                         detail=f"Partial name overlap: {', '.join(sorted(shared))}.")


def _check_id_presence(parsed: ParsedCase) -> BlockingCheck:
    return BlockingCheck(name="id_presence", result="unknown",
                         detail="No structured identifier provided in the screened fields to compare.")


def run_blocking_checks(parsed: ParsedCase) -> BlockingResult:
    checks = [
        _check_entity_type(parsed),
        _check_country(parsed),
        _check_name_overlap(parsed),
        _check_id_presence(parsed),
    ]
    fails = [c.name for c in checks if c.result == "fail"]
    summary = ("Hard-fact conflicts on: " + ", ".join(fails)) if fails else "No hard-fact conflicts detected."
    return BlockingResult(checks=checks, summary=summary)


def format_blocking(result: BlockingResult) -> str:
    lines = [f"- {c.name}: {c.result.upper()} — {c.detail}" for c in result.checks]
    return "Deterministic blocking checks:\n" + "\n".join(lines) + f"\nSummary: {result.summary}"
