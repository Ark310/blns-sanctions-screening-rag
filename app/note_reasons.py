"""Read each past alert's analyst note ONCE, with the AI, into the reasons it gives.

Notes are free text ("company names are different", "client/bene in BC, match in
burma", "NOB was also different"), which a phrase list cannot cover. The AI only
READS the note here; whether a reason still holds on a new alert is decided by
Python (app/reason_checks.py) from the scored fields. Done when a case is loaded
into the history, so screening an alert costs no extra AI call.

    python -m app.note_reasons            read every note not read yet
    python -m app.note_reasons --all      read every note again
"""
import argparse
import re

from pydantic import BaseModel, Field, field_validator

REASON_TYPES = ("different name", "different location", "different date of birth", "deceased",
                "different business", "other")

SYSTEM = (
    "You read a compliance analyst's note on a watchlist hit that was cleared (whitelisted) and list "
    "the reasons the analyst gives for it not being a match. Use only these reason types:\n"
    "- different name: our customer's name differs from the listed name (e.g. 'surname differs', "
    "'not the same entity name')\n"
    "- different location: our customer is in a different place from the listed party (country, "
    "province/state, city or address; e.g. 'customer in Ontario, hit in Peru', 'based in Lagos'). "
    "Give its level: the broadest place the analyst compares - \"country\" when either side is named "
    "by its country ('customer in Ontario, hit in Peru' -> country), \"state\" for province/state, "
    "\"city\" for city, \"address\" for street addresses; \"country\" when the note does not say\n"
    "- different date of birth: different DOB or age\n"
    "- deceased: the listed person has died\n"
    "- different business: different nature of business / industry / occupation\n"
    "- other: any other reason (e.g. below threshold, different gender, not our client)\n"
    "For each reason, detail is the analyst's OWN words for it, copied from the note (at most 20 "
    "words) - never words the note does not contain. Only list reasons the note actually states; a "
    "note with no reason (e.g. only a web link) gives an empty list. "
    'Respond with ONLY this JSON: {"reasons": [{"reason": "<type>", "detail": "<text>", '
    '"level": "country"|"state"|"city"|"address"|""}]} (level only for different location, else "")'
)

LEVELS = ("country", "state", "city", "address")


class NoteReason(BaseModel):
    reason: str
    detail: str = ""
    level: str = ""                       # different location only: country / state / city / address

    @field_validator("level", mode="before")
    @classmethod
    def _level(cls, v):
        v = str(v or "").strip().lower()
        return {"province": "state", "province/state": "state"}.get(v, v)

    @field_validator("reason", mode="before")
    @classmethod
    def _known(cls, v):
        v = str(v or "").strip().lower()
        return v if v in REASON_TYPES else "other"


class NoteReasons(BaseModel):
    reasons: list[NoteReason] = Field(default_factory=list)


def from_note(detail: str, remarks: str, share: float = 0.8) -> bool:
    """Whether a detail is the note's own words: at least `share` of its words appear in
    the note. Substring match, because notes often lose their line breaks and run
    words together ("not a matchcompany names different"). A detail that fails is
    dropped (the reason type is kept), so the audit trail never shows words the
    analyst did not write."""
    note = (remarks or "").lower()
    words = re.findall(r"[a-z0-9]+", (detail or "").lower())
    return bool(words) and sum(w in note for w in words) / len(words) >= share


def read_note(llm, remarks: str) -> list[dict]:
    """The reasons stated in one analyst note, as [{'reason', 'detail', 'level'}]."""
    if not (remarks or "").strip():
        return []
    out: NoteReasons = llm.chat_json(SYSTEM, f"Analyst note:\n{remarks}", NoteReasons, think=False)
    seen, reasons = set(), []
    for r in out.reasons:
        # A location reason that does not say which place is a country reason (decided).
        level = "" if r.reason != "different location" else (r.level if r.level in LEVELS else "country")
        detail = r.detail.strip() if from_note(r.detail, remarks) else ""
        key = (r.reason, detail.lower(), level)
        if key not in seen:
            seen.add(key)
            reasons.append(dict(reason=r.reason, detail=detail, level=level))
    return reasons


def annotate(history, llm, every: bool = False, log=print) -> tuple[int, int]:
    """Read the notes of the history's cases; (read, failed)."""
    todo = history.cases_without_note_reasons(every=every)
    done = failed = 0
    for i, (cid, remarks) in enumerate(todo, 1):
        try:
            reasons = read_note(llm, remarks)
        except Exception as e:                                    # noqa: BLE001
            failed += 1
            log(f"[notes] {cid}: failed ({type(e).__name__})")
            continue
        history.set_note_reasons(cid, remarks, reasons)
        done += 1
        if i % 50 == 0 or i == len(todo):
            log(f"[notes] {i}/{len(todo)}")
    return done, failed


def main():
    from app.config import get_settings
    from app.llm import LLMClient
    from rag.history import HistoryStore

    parser = argparse.ArgumentParser(description="Read the history's analyst notes with the AI")
    parser.add_argument("--all", action="store_true", help="read every note again")
    args = parser.parse_args()
    s = get_settings()
    llm = LLMClient(s.ollama_base_url, s.llm_model, temperature=s.llm_temperature, max_retries=s.llm_max_retries)
    done, failed = annotate(HistoryStore(s.history_db), llm, every=args.all)
    print(f"[notes] read {done}, failed {failed}")


if __name__ == "__main__":
    main()
