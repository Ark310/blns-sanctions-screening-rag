import json
import os

VALID_STEPS = (
    "match_quality",
    "risk_classification",
    "similarity_judge",
    "no_precedent_disposition",
    "final_disposition",
)


def load_hybrid_prompt_config(path: str | None) -> dict:
    """Load per-step prompt instruction defaults from a JSON file.

    Returns {} when the path is falsy, the file is missing, or the content is
    invalid — never raises, so a bad config file cannot take the endpoint down.
    Only string values for known steps are kept.
    """
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in VALID_STEPS and isinstance(v, str)}
