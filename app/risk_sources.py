"""Risk source and rating for /adjudicate/fastv3, from config/risk_sources.json.

The listing's risk is NOT judged by the LLM in fastv3. Python reads the listing
wording (patterns per source type) and the analyst tags on previously CONFIRMED
cases of the same person, and takes the rating the compliance owner set for each
source type. When several match, the highest rating applies; no match at all is
source type 24 ("no risk wording found").
"""
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config", "risk_sources.json")
RATING_ORDER = {"Low": 0, "Medium": 1, "High": 2}
CONFIRMED_VERDICTS = {"likely_match", "pep"}
NO_WORDING_ID = 24


@dataclass
class RiskSource:
    id: int | str
    category: str
    source: str
    rating: str
    evidence: str            # the listing words or history case that triggered it


@dataclass
class RiskAssessment:
    rating: str
    category: str
    sources: list[RiskSource] = field(default_factory=list)

    def summary(self) -> str:
        return "; ".join(f"{s.source} [{s.rating}] ({s.evidence})" for s in self.sources)


@lru_cache
def load_policy(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    for s in cfg["sources"]:
        if s["rating"] not in RATING_ORDER:
            raise ValueError(f"risk source {s['id']}: rating must be High/Medium/Low, got {s['rating']!r}")
        s["_compiled"] = [re.compile(p, re.IGNORECASE) for p in s["patterns"]]
    return cfg


def assess_risk(listing_text: str, same_person_history=(), path: str = CONFIG_PATH) -> RiskAssessment:
    cfg = load_policy(path)
    text = re.sub(r"\s+", " ", listing_text or "")
    found: list[RiskSource] = []
    for s in cfg["sources"]:
        for rx in s["_compiled"]:
            m = rx.search(text)
            if m:
                found.append(RiskSource(s["id"], s["category"], s["source"], s["rating"],
                                        f'listing: "{m.group(0)}"'))
                break
    tag_map = {k: v for k, v in cfg.get("history_tags", {}).items() if not k.startswith("_")}
    tagged: dict[str, list[str]] = {}          # tag -> confirmed case ids carrying it
    for past in same_person_history or ():
        meta = past.metadata or {}
        if meta.get("verdict") not in CONFIRMED_VERDICTS:
            continue
        for tag in (t.strip().lower() for t in (meta.get("tags") or "").split(",")):
            if tag in tag_map:
                tagged.setdefault(tag, []).append(past.id)
    for tag, ids in tagged.items():
        t = tag_map[tag]
        found.append(RiskSource(f"tag:{tag}", t["category"], t["source"], t["rating"],
                                "history: confirmed case " + ", ".join(ids)))
    if not found:
        s = next(x for x in cfg["sources"] if x["id"] == NO_WORDING_ID)
        found = [RiskSource(s["id"], s["category"], s["source"], s["rating"], "no risk wording")]
    top = max(found, key=lambda f: RATING_ORDER[f.rating])
    return RiskAssessment(rating=top.rating, category=top.category, sources=found)
