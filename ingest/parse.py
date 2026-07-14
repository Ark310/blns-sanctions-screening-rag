import re

import ftfy

_WS = re.compile(r"\s+")


def normalize_text(s: str | None) -> str:
    """Repair encoding artifacts and collapse whitespace. None -> ''."""
    if not s:
        return ""
    fixed = ftfy.fix_text(str(s))
    return _WS.sub(" ", fixed).strip()


def parse_search_fields(fields: str | None, values: str | None) -> dict:
    """Best-effort align field names to comma-joined values.

    Always returns a normalized 'raw'. Only splits into per-field keys when
    the counts match exactly, since address values can contain commas.
    """
    names = [normalize_text(f) for f in (fields or "").split(",") if f.strip()]
    raw_vals = [normalize_text(v) for v in (values or "").split(",")]
    result = {"raw": ", ".join(raw_vals) if raw_vals != [""] else ""}
    if names and len(names) == len(raw_vals):
        for name, val in zip(names, raw_vals):
            result[name] = val
    return result
