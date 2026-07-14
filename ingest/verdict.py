# package marker
from app.llm import LLMError
from models.schemas import VerdictLabel

_NEGATIVE = [
    "not a match",
    "does not appear to be",
    "not a positive match",
    "no match",
    "unlikely",
]
_POSITIVE = [
    "positive match",
    "is a match",
    "appears to be a match",
    "confirmed match",
    "true match",
]


def _tags(text: str) -> list[str]:
    tags = []
    if "different location" in text or "different address" in text:
        tags.append("different location")
    if "different name" in text:
        tags.append("different name")
    if "below the threshold" in text or "below threshold" in text or "less than 100k" in text:
        tags.append("below threshold")
    if "pep" in text:
        tags.append("pep")
    if "soe" in text or "state owned" in text or "state-owned" in text:
        tags.append("soe")
    if "adverse media" in text:
        tags.append("adverse media")
    return tags


def heuristic_verdict(remarks: str | None) -> VerdictLabel:
    text = (remarks or "").lower()
    tags = _tags(text)
    if any(p in text for p in _NEGATIVE):
        label = "likely_not_match"
    elif any(p in text for p in _POSITIVE):
        label = "likely_match"
    elif "pep" in text:
        label = "pep"
    else:
        label = "unclear"
    return VerdictLabel(label=label, tags=tags)


VERDICT_SYSTEM = (
    "You classify a compliance analyst's disposition note about a watchlist "
    "alert. Decide the analyst's conclusion. Respond with ONLY a JSON object: "
    '{"label": one of "likely_match"|"likely_not_match"|"pep"|"unclear", '
    '"tags": array of short lowercase reason strings}. Base your answer only on '
    "the note; do not invent facts."
)


def verdict_user_prompt(remarks: str) -> str:
    return f"Analyst note:\n\"\"\"\n{remarks}\n\"\"\"\n\nClassify it."


def extract_verdict(remarks: str | None, llm=None) -> VerdictLabel:
    if llm is None:
        return heuristic_verdict(remarks)
    try:
        return llm.chat_json(VERDICT_SYSTEM, verdict_user_prompt(remarks or ""), VerdictLabel)
    except LLMError:
        return heuristic_verdict(remarks)
