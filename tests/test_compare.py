# tests/test_compare.py
from compare import compare_pair, verdict


def _resp(disp, conf=0.8, cat="Adverse Media"):
    return {"id": "1", "disposition": disp, "confidence": conf,
            "risk": {"category": cat, "level": "Medium"} if cat else None}


def test_compare_pair_agreement_and_correctness():
    rec = compare_pair(_resp("CLEAR"), _resp("CLEAR"), expected="CLEAR")
    assert rec["agree"] is True
    assert rec["a_correct"] is True and rec["b_correct"] is True
    assert rec["needs_review"] is False


def test_compare_pair_divergence_scored_against_expected():
    rec = compare_pair(_resp("CLEAR"), _resp("REVIEW"), expected="CLEAR")
    assert rec["agree"] is False
    assert rec["a_correct"] is True and rec["b_correct"] is False
    assert "disposition" in rec["diverged_fields"]
    assert rec["needs_review"] is False        # expected known -> no human needed


def test_compare_pair_divergence_without_expected_needs_review():
    rec = compare_pair(_resp("FLAG"), _resp("REVIEW"), expected=None)
    assert rec["agree"] is False
    assert rec["needs_review"] is True         # diverged + no reference -> human decides


def test_verdict_picks_winner():
    recs = [
        compare_pair(_resp("CLEAR"), _resp("REVIEW"), "CLEAR"),   # A right
        compare_pair(_resp("FLAG"), _resp("REVIEW"), "REVIEW"),   # B right
        compare_pair(_resp("REVIEW"), _resp("REVIEW"), "REVIEW"), # tie-correct
    ]
    v = verdict(recs)
    assert v["n"] == 3
    assert v["a_correct"] == 2 and v["b_correct"] == 2
    assert v["winner"] in ("A", "B", "tie")
    assert set(v["needs_review"]) == set()


def test_verdict_insufficient_when_no_expected():
    recs = [compare_pair(_resp("FLAG"), _resp("REVIEW"), None)]
    v = verdict(recs)
    assert v["winner"] == "insufficient"       # can't crown a winner with no reference
    assert v["needs_review"] == ["1"]


def test_load_prompts_none_and_file(tmp_path):
    from compare import load_prompts
    assert load_prompts(None) == {}
    import json
    p = tmp_path / "pr.json"
    p.write_text(json.dumps({"match_quality": "m", "bogus": "x"}), encoding="utf-8")
    got = load_prompts(str(p))
    assert got == {"match_quality": "m"}     # validated via prompt_config (bogus dropped)
