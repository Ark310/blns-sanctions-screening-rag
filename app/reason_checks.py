"""Turn an analyst's written reason into facts Python can check on a NEW alert.

Used by /adjudicate/fastv4.1: when a past alert was cleared "DIFFERENT LOCATION",
the question "does that reason still hold for this alert?" is answered from the
comparison trace wherever possible, so the AI is only needed for reasons written
in free text (e.g. "below threshold", "different occupation").

Each reason found gives one of:
  holds          the same fact is true of this alert (e.g. the location differs too)
  fails          the fact is NOT true of this alert (e.g. the location now matches)
  not_checkable  this alert lacks the data to tell
Overall: fails if any check fails; holds if at least one holds and none fail;
otherwise not_checkable.
"""
import re

REASONS = (
    ("different location", r"different\s+(location|address|country|city)|location\s+(is\s+)?different|not\s+the\s+same\s+location"),
    ("different date of birth", r"different\s+(date\s+of\s+birth|dob|birth\s*date|age)|(dob|date\s+of\s+birth)\s+(is\s+)?different"),
    ("different name", r"different\s+name|name\s+(is\s+)?different|partial\s+name"),
    ("deceased", r"\bdeceased\b|\bdied\b|passed\s+away"),
)
_LOCATION = ("address.country", "address.city", "address.state")
_CHECKABLE = {reason for reason, _ in REASONS}


def _rows(trace):
    return {r.field: r for r in trace.comparisons if r.method != "not_evaluated"}


# The place an analyst's "different location" compares, as read by the AI (see
# app/note_reasons.py). The street is never scored, so an address reason - and a
# reason with no level (the phrase list) - reads all three scored fields.
_LEVEL_FIELDS = {"country": ("address.country",), "state": ("address.state",),
                 "city": ("address.city",), "address": _LOCATION}


def _check(reason, trace, listing_text, level=""):
    by = _rows(trace)
    if reason == "different location":
        fields = _LEVEL_FIELDS.get(level, _LOCATION)
        known = [by[f] for f in fields if f in by and by[f].result != "unknown"]
        if not known:
            return "not_checkable", f"no {level if fields != _LOCATION else 'location'} to compare on this alert"
        diff = [r for r in known if r.result == "mismatch"]
        detail = "; ".join(f"{r.field.split('.')[-1]}: ours {r.input_value} / listed {r.candidate_value} ({r.result})"
                           for r in known)
        return ("holds" if diff else "fails"), detail
    if reason == "different date of birth":
        r = by.get("dob")
        if not r or r.result == "unknown":
            return "not_checkable", "no date of birth to compare on this alert"
        return ("fails" if r.result == "exact" else "holds"), f"dob: ours {r.input_value} / listed {r.candidate_value} ({r.result})"
    if reason == "different name":
        r = by.get("name")
        if not r or r.result == "unknown":
            return "not_checkable", "no name to compare"
        return ("fails" if r.result == "exact" else "holds"), f"name: {r.score_contribution:.2f} ({r.result})"
    if reason == "deceased":
        hit = re.search(r"\bdeceased\b|\bdied\b|date of death", listing_text or "", re.I)
        return ("holds", "listing mentions death") if hit else ("not_checkable", "listing does not mention death")
    return "not_checkable", ""


def check_reason(remarks: str, trace, listing_text: str, reasons: list[dict] | None = None) -> dict:
    """{'result': holds|fails|not_checkable, 'checks': [...], 'summary': str}

    reasons: what the AI read from the note when the case was loaded (see
    app/note_reasons.py), [{'reason', 'detail', 'level'}]. When given they replace the
    phrase list below; a different location is checked at its level only (country,
    state, city); a reason Python has no field for (different business, other) is
    not_checkable. None (the note was never read) falls back to the phrase list."""
    checks = []
    if reasons is not None:
        seen = set()
        for r in reasons:
            reason, note = r.get("reason", "other"), (r.get("detail") or "").strip()
            level = (r.get("level") or "") if reason == "different location" else ""
            label = reason + (f", {level}" if level else "") + (f" ({note})" if note else "")
            if reason in _CHECKABLE:
                if (reason, level) in seen:
                    continue
                seen.add((reason, level))
                result, detail = _check(reason, trace, listing_text, level)
            else:
                result, detail = "not_checkable", "Python has no field to check this"
            checks.append(dict(reason=label, result=result, detail=detail))
    else:
        for reason, rx in REASONS:
            if re.search(rx, remarks or "", re.I):
                result, detail = _check(reason, trace, listing_text)
                checks.append(dict(reason=reason, result=result, detail=detail))
    if any(c["result"] == "fails" for c in checks):
        overall = "fails"
    elif any(c["result"] == "holds" for c in checks):
        overall = "holds"
    else:
        overall = "not_checkable"
    summary = "; ".join(f"{c['reason']}: {c['result'].upper()} ({c['detail']})" for c in checks) or \
        "no checkable reason in the analyst's words"
    return dict(result=overall, checks=checks, summary=summary)
