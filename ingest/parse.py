import re

import ftfy

_WS = re.compile(r"\s+")


def normalize_text(s: str | None) -> str:
    """Repair encoding artifacts and collapse whitespace. None -> ''."""
    if not s:
        return ""
    fixed = ftfy.fix_text(str(s))
    return _WS.sub(" ", fixed).strip()
