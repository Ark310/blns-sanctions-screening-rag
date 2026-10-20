# -*- coding: utf-8 -*-
"""Compare the local AI review (gpt-oss on this GPU) with another model, e.g. public ChatGPT,
on the same MADE-UP cases - no customer data. Manual: you paste the prompts into ChatGPT.

  python validate_ai.py export    writes validation/manual/ :
                                    prompts/<case>.txt   paste one into a NEW ChatGPT chat
                                    answers/<case>.json  paste ChatGPT's JSON reply here (empty now)
                                    local.json           the local model's answers, same cases
  python validate_ai.py compare   reads the answers, runs Python's checks on both models, and
                                  writes validation/manual/report.md (also printed)

Each prompt file is self-contained: the system prompt the local model gets, then the case.

Automatic side-by-side runs (same prompts, schema and Python checks for every model):
  python validate_ai.py sonnet  [models]   5 made-up cases      -> validation/sonnet/report.md
  python validate_ai.py complex [models]   the complicated case -> validation/complex/report.md
  models: local, sonnet, groq-120b, groq-120b-high, groq-20b, groq-qwen (default: local sonnet). Groq needs GROQ_API_KEY.
"""
import json
import re
import sys
import time
from pathlib import Path

from app import ai_review
from app.ai_review import AIReview, SYSTEM_PROMPT, build_prompt, python_checks
from app.gateway2 import Gateway2Config, chunk_payload, ollama_embedder, payload_similarity, score_candidate, _unit

OUT = Path(__file__).resolve().parent / "validation" / "manual"
SEP = "-" * 40


def listing(name, city, country, dob="", extra="", notes="Program SDGT"):
    return (f"Entity Name: {name} Reference No.:58219 Reason: OFAC SDN Notes: {notes} "
            f"Address Information {SEP} Address Type: Unknown City: {city} Country: {country} "
            f"AKA Listing NOT AVAILABLE Additional Information {SEP} " + (f"DOB: {dob} " if dob else "") + extra)


def person(**kw):
    return dict(ClientID="test-client", Entity_Name="Jane Doe", Entity_Type="Individual", Entity_DOB="1980-05-10",
                Entity_Country="Canada", State="Ontario", City="Toronto", Entity_Identification=None) | kw


JANE_PREV = person(WL_ID=101, Source_ID="old-101",
                   Matched_Payload=listing("JANE DOE", "Chicago", "United States", "1955-02-01",
                                           "Nationality: United States"),
                   Analyst_Remarks="Customer is Canadian and born in 1980. The listed person is American and born "
                                   "in 1955. Based on the DOB and country differences this is not the same individual.")
JANE_DOB_ONLY = JANE_PREV | dict(WL_ID=102, Analyst_Remarks="DOB mismatch: customer born 1980-05-10, listed person "
                                                            "born 1955-02-01. Different individuals.")
DAVID_PREV = person(WL_ID=103, Source_ID="old-103", Entity_Name="David Glen Johnson", Entity_DOB="1962-08-10",
                    State="British Columbia", City="Maple Ridge",
                    Matched_Payload=listing("DAVID ALI JOHNSON", "Washington", "United States"),
                    Analyst_Remarks="Different middle name (Glen vs Ali); not the same person.")
OMAR_PREV = person(WL_ID=104, Source_ID="old-104", Entity_Name="Omar Haddad", Entity_DOB="1975-03-02",
                   Matched_Payload=listing("OMAR HADDAD", "Tehran", "Iran", "1948",
                                           notes="Program SDGT. Reported deceased 2015"),
                   Analyst_Remarks="Listed person lives in Iran and is reported deceased (2015). Our customer is a "
                                   "living Canadian resident. Not a match.")
CORP_PREV = person(WL_ID=105, Source_ID="old-105", Entity_Name="Northwind Metals Ltd", Entity_Type="Organization",
                   Entity_DOB=None, State="British Columbia", City="Vancouver", Entity_Identification="BC1234567",
                   Matched_Payload=listing("NORTHWIND METALS LLC", "Moscow", "Russia", "",
                                           "Registration Number: 1020000000001"),
                   Analyst_Remarks="Customer is a BC-registered company (BC1234567). Listed entity is registered in "
                                   "Russia under a different registration number. Different companies.")


def cur(prev, **kw):
    """The current alert: the previous one's customer fields, changed as given."""
    return {k: prev[k] for k in ("ClientID", "Entity_Name", "Entity_Type", "Entity_DOB", "Entity_Country", "State",
                                 "City", "Entity_Identification", "Matched_Payload")} | kw


# id: (what it tests, the expected decision, current alert, previous whitelisted case)
CASES = {
    "A_values_changed_same_relationships": (
        "Blocked party now England / born 1962: still a DOB and country mismatch", "PRIOR_ADJUDICATION_APPEARS_APPLICABLE",
        cur(JANE_PREV, Matched_Payload=listing("JANE DOE", "London", "England", "1962-09-17",
                                               "Nationality: United Kingdom")), JANE_PREV),
    "B_customer_dob_missing": (
        "Customer DOB missing now; DOB was a reason", "MANUAL_REVIEW_REQUIRED",
        cur(JANE_PREV, Entity_DOB=None), JANE_PREV),
    "C_dob_now_matches": (
        "DOB was the only reason; blocked DOB now equals the customer's", "PRIOR_ADJUDICATION_NOT_APPLICABLE",
        cur(JANE_DOB_ONLY, Matched_Payload=listing("JANE DOE", "Chicago", "United States", "1980-05-10",
                                                   "Nationality: United States")), JANE_DOB_ONLY),
    "D_blocked_party_now_company": (
        "Blocked party is now a company", "MANUAL_REVIEW_REQUIRED",
        cur(JANE_PREV, Matched_Payload=listing("JANE DOE TRADING LTD", "Chicago", "United States")), JANE_PREV),
    "E_passport_now_matches": (
        "Old reasons hold, but the passport number now matches", "MANUAL_REVIEW_REQUIRED",
        cur(JANE_PREV, Entity_Identification="AB1234567",
            Matched_Payload=listing("JANE DOE", "Chicago", "United States", "1955-02-01",
                                    "Nationality: United States Passport Number: AB1234567")), JANE_PREV),
    "F_middle_name_gone": (
        "Middle name was the reason; listing now has no middle name", "MANUAL_REVIEW_REQUIRED",
        cur(DAVID_PREV, Matched_Payload=listing("DAVID JOHNSON", "Washington", "United States")), DAVID_PREV),
    "G_deceased_note_missing": (
        "Reason was country + 'reported deceased'; new listing no longer says deceased", "MANUAL_REVIEW_REQUIRED",
        cur(OMAR_PREV, Matched_Payload=listing("OMAR HADDAD", "Tehran", "Iran", "1948")), OMAR_PREV),
    "H_company_other_registration": (
        "Different registration number and country still hold for the company", "PRIOR_ADJUDICATION_APPEARS_APPLICABLE",
        cur(CORP_PREV, Matched_Payload=listing("NORTHWIND METALS LLC", "Saint Petersburg", "Russia", "",
                                               "Registration Number: 1157847012345")), CORP_PREV),
}


def retrieval(current, previous, embed):
    sim = payload_similarity(_unit(embed(chunk_payload(current["Matched_Payload"]))),
                             _unit(embed(chunk_payload(previous["Matched_Payload"]))))
    return score_candidate(current, previous, sim, Gateway2Config())


def export():
    (OUT / "prompts").mkdir(parents=True, exist_ok=True)
    (OUT / "answers").mkdir(parents=True, exist_ok=True)
    embed = ollama_embedder(Gateway2Config())
    chat = ai_review.ollama_chat(ai_review.AIReviewConfig())
    local = {}
    for cid, (what, expected, current, previous) in CASES.items():
        prompt = build_prompt(current, previous, retrieval(current, previous, embed))
        (OUT / "prompts" / f"{cid}.txt").write_text(
            "INSTRUCTIONS\n" + SYSTEM_PROMPT + "\n\nReply with the JSON object only.\n\n" + "=" * 70 + "\n\n" + prompt,
            encoding="utf-8")
        answer = OUT / "answers" / f"{cid}.json"
        if not answer.exists():
            answer.write_text("", encoding="utf-8")
        started = time.time()
        content, info = chat(SYSTEM_PROMPT, prompt)
        local[cid] = dict(raw=content, seconds=round(time.time() - started, 1), call=info)
        print(f"{cid}: local model answered in {local[cid]['seconds']}s")
    (OUT / "local.json").write_text(json.dumps(local, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nPrompts: {OUT / 'prompts'}\nPaste each ChatGPT reply into: {OUT / 'answers'}")


def _parse(text):
    """The JSON object in a reply, ignoring ```json fences or text around it."""
    m = re.search(r"\{.*\}", text or "", re.S)
    return AIReview.model_validate_json(m.group(0)) if m else None


def _summary(text, current, previous):
    try:
        review = _parse(text)
    except Exception as e:                                        # noqa: BLE001
        return dict(error=f"invalid: {type(e).__name__}")
    if review is None:
        return dict(error="no answer")
    raw = review.model_copy(deep=True)
    checked, notes = python_checks(review, current, previous)
    return dict(raw=raw.decision, final=checked.decision, notes=notes, confidence=raw.confidence,
                rationales={r.rationale_type: r.rationale_status for r in raw.rationales},
                reasoning=raw.reasoning)


def _short(d):
    return {"PRIOR_ADJUDICATION_APPEARS_APPLICABLE": "APPLICABLE", "MANUAL_REVIEW_REQUIRED": "MANUAL",
            "PRIOR_ADJUDICATION_NOT_APPLICABLE": "NOT_APPLICABLE"}.get(d, d or "-")


def compare():
    local = json.loads((OUT / "local.json").read_text(encoding="utf-8"))
    rows, detail, score = [], [], {"local": [0, 0, 0], "chatgpt": [0, 0, 0]}   # raw right, final right, corrected
    for cid, (what, expected, current, previous) in CASES.items():
        got = {"local": _summary(local[cid]["raw"], current, previous),
               "chatgpt": _summary((OUT / "answers" / f"{cid}.json").read_text(encoding="utf-8"), current, previous)}
        cells = []
        for who, s in got.items():
            if "error" in s:
                cells.append(s["error"])
                continue
            score[who][0] += s["raw"] == expected
            score[who][1] += s["final"] == expected
            score[who][2] += s["raw"] != s["final"]
            cells.append(_short(s["raw"]) + ("" if s["raw"] == s["final"] else f" -> {_short(s['final'])}")
                         + (" ✓" if s["final"] == expected else " ✗"))
        rows.append(f"| {cid} | {_short(expected)} | {cells[0]} | {cells[1]} |")
        detail.append(f"### {cid}\n{what}. Expected **{_short(expected)}**.\n")
        for who, s in got.items():
            if "error" in s:
                detail.append(f"- **{who}**: {s['error']}")
                continue
            detail.append(f"- **{who}**: AI {_short(s['raw'])} (confidence {s['confidence']}), final {_short(s['final'])}. "
                          f"Rationales: {', '.join(f'{k} {v}' for k, v in s['rationales'].items()) or 'none'}.")
            detail.append(f"  - Reasoning: {s['reasoning']}")
            for n in s["notes"]:
                detail.append(f"  - Python: {n}")
        detail.append("")
    n = len(CASES)
    report = "\n".join([
        "# Local gpt-oss vs ChatGPT - AI review on made-up cases\n",
        "Cells: the AI's decision, `->` Python's correction if any, then ✓/✗ against the expected decision.\n",
        "| Case | Expected | Local gpt-oss | ChatGPT |", "|---|---|---|---|", *rows, "",
        "| | Local gpt-oss | ChatGPT |", "|---|---|---|",
        f"| AI alone right | {score['local'][0]}/{n} | {score['chatgpt'][0]}/{n} |",
        f"| Right after Python's checks | {score['local'][1]}/{n} | {score['chatgpt'][1]}/{n} |",
        f"| Decisions Python had to change | {score['local'][2]} | {score['chatgpt'][2]} |", "",
        "## Per case\n", *detail])
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(report)


# --------------------------------------------------- local vs Claude Sonnet --
SONNET_CASES = ["A_values_changed_same_relationships", "C_dob_now_matches", "E_passport_now_matches",
                "F_middle_name_gone", "G_deceased_note_missing"]

# The reasons each case's analyst note actually gives - each a group of rationale types that
# count as the same reason - and the status each should have now. Used to score output quality.
EXPECTED_REASONS = {
    "A_values_changed_same_relationships": [({"DOB_MISMATCH", "AGE_MISMATCH"}, "STILL_APPLIES"),
                                            ({"COUNTRY_MISMATCH", "NATIONALITY_MISMATCH"}, "STILL_APPLIES")],
    "C_dob_now_matches": [({"DOB_MISMATCH", "AGE_MISMATCH"}, "NO_LONGER_APPLIES")],
    "E_passport_now_matches": [({"DOB_MISMATCH", "AGE_MISMATCH"}, "STILL_APPLIES"),
                               ({"COUNTRY_MISMATCH", "NATIONALITY_MISMATCH"}, "STILL_APPLIES")],
    "F_middle_name_gone": [({"DIFFERENT_MIDDLE_NAME", "NAME_VARIATION"}, "CANNOT_DETERMINE")],
    "G_deceased_note_missing": [({"COUNTRY_MISMATCH", "LOCATION_MISMATCH", "ADDRESS_MISMATCH"}, "STILL_APPLIES"),
                                ({"OTHER_DISTINGUISHING_INFORMATION"}, "CANNOT_DETERMINE")],
}
# A case where the AI itself should name new contradictory information (not leave it to Python).
EXPECTED_CONTRADICTION = {"E_passport_now_matches": ("passport", "identif", " id")}

SONNET_OUT = Path(__file__).resolve().parent / "validation" / "sonnet"


def sonnet_chat(model="sonnet"):
    """The same system prompt, case prompt and JSON schema through the Claude Code CLI, with no
    tools, settings, MCP servers or project files. Returns (answer JSON, info) like ollama_chat."""
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("claude")
    work = Path(tempfile.mkdtemp(prefix="sonnet_"))             # empty folder: no CLAUDE.md is read
    (work / "system.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
    schema = json.dumps(AIReview.model_json_schema())

    def chat(system, user):
        started = time.time()
        p = subprocess.run([exe, "-p", "--model", model, "--system-prompt-file", "system.txt", "--tools", "",
                            "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                            "--output-format", "json", "--json-schema", schema],
                           input=user, capture_output=True, text=True, encoding="utf-8", cwd=work, timeout=300)
        wall = time.time() - started
        data = json.loads(p.stdout)
        if data.get("is_error") or data.get("structured_output") is None:
            raise RuntimeError(f"Sonnet call failed: {data.get('subtype')} {data.get('result')!s:.200}")
        usage = data.get("modelUsage", {})
        main = next((u for k, u in usage.items() if "sonnet" in k), {})
        return json.dumps(data["structured_output"]), dict(
            model=next((k for k in usage if "sonnet" in k), model), total_s=round(wall, 2),
            model_s=round((data.get("duration_api_ms") or 0) / 1000, 2),
            output_tokens=main.get("outputTokens"), cost_usd=data.get("total_cost_usd"))
    return chat


# Groq Cloud (OpenAI-compatible API). Prices per 1M tokens (input, output) from
# console.groq.com/docs/models, 2026-10: used only to price the test calls.
# name: (model, $ in, $ out, reasoning effort, extra request fields)
GROQ_MODELS = {
    "groq-120b": ("openai/gpt-oss-120b", 0.15, 0.60, "low", {}),
    "groq-120b-high": ("openai/gpt-oss-120b", 0.15, 0.60, "high", {}),
    "groq-20b": ("openai/gpt-oss-20b", 0.075, 0.30, "low", {}),
    # Qwen needs reasoning_format parsed/hidden with JSON output (raw is refused).
    "groq-qwen": ("qwen/qwen3.8-27b", 0.80, 4.00, "high", {"reasoning_format": "parsed"}),
}


class GroqDailyLimit(RuntimeError):
    """The free tier's daily token or request allowance is used up."""


def groq_key():
    """GROQ_API_KEY from the environment, else from the user's saved environment variables
    (so a key set with SetEnvironmentVariable works without restarting anything). Never printed."""
    import os
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "GROQ_API_KEY")[0]
        except OSError:
            key = None
    if not key:
        raise SystemExit("GROQ_API_KEY is not set. In PowerShell: "
                         "[Environment]::SetEnvironmentVariable('GROQ_API_KEY', '<your key>', 'User')")
    return key


def strict_schema(schema):
    """The AIReview JSON schema in Groq's strict form: every property required, objects closed,
    optional values as a null union, no defaults."""
    import copy
    s = copy.deepcopy(schema)

    def fix(node):
        if isinstance(node, dict):
            node.pop("default", None)
            node.pop("title", None)
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
    fix(s)
    return s


def groq_chat(name="groq-120b"):
    """The same system prompt, case prompt and schema through Groq Cloud. Returns (answer JSON, info)."""
    import httpx
    model, price_in, price_out, effort, extra = GROQ_MODELS[name]
    key = groq_key()
    schema = strict_schema(AIReview.model_json_schema())

    def chat(system, user):
        # The free tier allows ~8K tokens a minute (about 2 calls): on 429 wait as Groq asks and
        # retry. Only the successful call is timed, so the waits never count as model speed.
        for attempt in range(8):
            started = time.time()
            r = httpx.post("https://api.groq.com/openai/v1/chat/completions", timeout=120,
                           headers={"Authorization": f"Bearer {key}"},
                           json={"model": model, "temperature": 0, "reasoning_effort": effort, **extra,
                                 "messages": [{"role": "system", "content": system},
                                              {"role": "user", "content": user}],
                                 "response_format": {"type": "json_schema", "json_schema": {
                                     "name": "ai_review", "strict": True, "schema": schema}}})
            wall = time.time() - started
            if r.status_code != 429:
                break
            wait = float(r.headers.get("retry-after") or 20)
            if wait > 120 or "per day" in r.text.lower():
                raise GroqDailyLimit(f"Groq daily limit reached (retry in {wait / 60:.0f} min): {r.text[:200]}")
            print(f"   (Groq rate limit - waiting {wait:.0f}s, not timed)")
            time.sleep(wait + 1)
        if r.status_code != 200:
            raise RuntimeError(f"Groq {r.status_code}: {r.text[:300]}")
        data = r.json()
        u = data.get("usage", {})
        if data["choices"][0].get("finish_reason") == "length":
            raise RuntimeError("Groq answer cut off at the output limit")
        cost = (u.get("prompt_tokens", 0) * price_in + u.get("completion_tokens", 0) * price_out) / 1e6
        return data["choices"][0]["message"]["content"], dict(
            model=model, total_s=round(wall, 2), model_s=round(u.get("total_time") or 0, 2),
            prompt_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"), cost_usd=cost)
    return chat


def _runners(names):
    """Model name -> chat function. Names: local, sonnet, groq-120b, groq-20b."""
    out = {}
    for n in names:
        if n == "local":
            chat = ai_review.ollama_chat(ai_review.AIReviewConfig())
            print("warming the local model (not timed) ...")
            chat("Reply with {}.", "{}")
            out["Local gpt-oss 20B"] = chat
        elif n == "sonnet":
            out["Claude Sonnet (CLI)"] = sonnet_chat()
        elif n in GROQ_MODELS:
            out[f"Groq {GROQ_MODELS[n][0].split('/')[-1]} ({GROQ_MODELS[n][3]})"] = groq_chat(n)
        else:
            raise SystemExit(f"unknown model {n!r}: use local, sonnet, {', '.join(GROQ_MODELS)}")
    return out


def _models_arg():
    return sys.argv[2:] or ["local", "sonnet"]


def _quality(cid, review):
    """How well the answer reads the analyst's note: expected reasons found with the right status,
    reasons invented, and (where due) new contradictory information named by the AI itself."""
    expected = EXPECTED_REASONS[cid]
    got = {r.rationale_type: r.rationale_status for r in review.rationales}
    found = sum(1 for types, _ in expected if types & got.keys())
    right_status = sum(1 for types, status in expected if any(got.get(t) == status for t in types))
    known = set().union(*(types for types, _ in expected))
    invented = sorted(t for t in got if t not in known)
    contradiction = None
    if cid in EXPECTED_CONTRADICTION:
        text = " ".join(review.new_contradictory_information + [review.reasoning]).lower()
        contradiction = bool(review.new_contradictory_information) and any(
            w in text for w in EXPECTED_CONTRADICTION[cid])
    return dict(found=found, right_status=right_status, expected=len(expected), invented=invented,
                contradiction=contradiction)


def sonnet():
    """Run the SONNET_CASES through the local model and Claude Sonnet, timed, and report."""
    SONNET_OUT.mkdir(parents=True, exist_ok=True)
    embed = ollama_embedder(Gateway2Config())
    runners = _runners(_models_arg())
    results = {}
    for cid in SONNET_CASES:
        what, expected, current, previous = CASES[cid]
        prompt = build_prompt(current, previous, retrieval(current, previous, embed))
        for who, chat in runners.items():
            try:
                content, info = chat(SYSTEM_PROMPT, prompt)
                review = AIReview.model_validate_json(content)
            except Exception as e:                                # noqa: BLE001
                results[(cid, who)] = dict(error=f"{type(e).__name__}: {e}"[:200])
                print(f"{cid} | {who}: ERROR {e}")
                continue
            raw = review.model_copy(deep=True)
            checked, notes = python_checks(review, current, previous)
            results[(cid, who)] = dict(raw=raw, final=checked.decision, notes=notes, info=info,
                                       quality=_quality(cid, raw))
            print(f"{cid} | {who}: {_short(raw.decision)} -> {_short(checked.decision)} in {info['total_s']}s")
    report = _sonnet_report(results, list(runners))
    (SONNET_OUT / "report.md").write_text(report, encoding="utf-8")
    (SONNET_OUT / "answers.json").write_text(json.dumps(
        {f"{c} | {w}": (r["raw"].model_dump() | {"info": r["info"], "python_checks": r["notes"]}) if "raw" in r else r
         for (c, w), r in results.items()}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n" + report)


def _sonnet_report(results, models):
    n = len(SONNET_CASES)
    rows, detail = [], []
    tot = {m: dict(alone=0, final=0, changed=0, secs=[], tokens=0, found=0, status=0, exp=0, invented=0,
                   contra=0, contra_due=0, cost=0.0, errors=0) for m in models}
    for cid in SONNET_CASES:
        what, expected = CASES[cid][0], CASES[cid][1]
        cells = []
        detail.append(f"### {cid}\n{what}. Expected **{_short(expected)}**.\n")
        for m in models:
            r, t = results[(cid, m)], tot[m]
            if "error" in r:
                t["errors"] += 1
                cells.append("error")
                detail.append(f"- **{m}**: {r['error']}")
                continue
            raw, q, info = r["raw"], r["quality"], r["info"]
            t["alone"] += raw.decision == expected
            t["final"] += r["final"] == expected
            t["changed"] += raw.decision != r["final"]
            t["secs"].append(info["total_s"])
            t["tokens"] += info.get("output_tokens") or 0
            t["cost"] += info.get("cost_usd") or 0
            t["found"] += q["found"]
            t["status"] += q["right_status"]
            t["exp"] += q["expected"]
            t["invented"] += len(q["invented"])
            if q["contradiction"] is not None:
                t["contra_due"] += 1
                t["contra"] += q["contradiction"]
            cells.append(_short(raw.decision) + ("" if raw.decision == r["final"] else f" -> {_short(r['final'])}")
                         + (" ✓" if r["final"] == expected else " ✗") + f" ({info['total_s']:.1f}s)")
            detail.append(
                f"- **{m}** ({info['total_s']:.1f}s): AI {_short(raw.decision)} (confidence {raw.confidence}), "
                f"final {_short(r['final'])}. Reasons: "
                + (", ".join(f"{x.rationale_type} {x.rationale_status}" for x in raw.rationales) or "none")
                + f". Note read: {q['found']}/{q['expected']} reasons found, {q['right_status']}/{q['expected']} "
                  f"with the right status" + (f", invented {', '.join(q['invented'])}" if q["invented"] else "")
                + ("" if q["contradiction"] is None else
                   f"; named the new contradiction itself: {'yes' if q['contradiction'] else 'NO'}") + ".")
            detail.append(f"  - Reasoning: {raw.reasoning}")
            if raw.new_contradictory_information:
                detail.append(f"  - New contradictory information: {'; '.join(raw.new_contradictory_information)}")
            for note in r["notes"]:
                detail.append(f"  - Python: {note}")
        rows.append(f"| {cid} | {_short(expected)} | " + " | ".join(cells) + " |")
        detail.append("")

    def avg(xs):
        return f"{sum(xs) / len(xs):.1f}s" if xs else "-"

    def stat(label, fn):
        return f"| {label} | " + " | ".join(fn(tot[m]) for m in models) + " |"
    summary = [
        "| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models),
        stat("**Right on its own**", lambda t: f"**{t['alone']}/{n}**"),
        stat("Right after Python's checks", lambda t: f"{t['final']}/{n}"),
        stat("Decisions Python had to change", lambda t: str(t["changed"])),
        stat("Analyst reasons found", lambda t: f"{t['found']}/{t['exp']}"),
        stat("... with the right status", lambda t: f"{t['status']}/{t['exp']}"),
        stat("Reasons invented (not in the note)", lambda t: str(t["invented"])),
        stat("Named the new contradiction itself", lambda t: f"{t['contra']}/{t['contra_due']}"),
        stat("Average time per case", lambda t: avg(t["secs"])),
        stat("Slowest / fastest", lambda t: f"{max(t['secs']):.1f}s / {min(t['secs']):.1f}s" if t["secs"] else "-"),
        stat("Output tokens (total)", lambda t: str(t["tokens"])),
        stat("Cost", lambda t: f"${t['cost']:.3f}" if t["cost"] else "$0 (local)"),
        stat("Errors", lambda t: str(t["errors"])),
    ]
    return "\n".join([
        f"# {' vs '.join(models)} - AI review on 5 made-up cases\n",
        "Same system prompt, case prompt and JSON schema for every model. Cells: the AI's decision, `->` Python's "
        "correction if any, ✓/✗ against the expected decision, time.\n",
        "| Case | Expected | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models), *rows, "",
        *summary, "", "## Per case\n", *detail])


# ------------------------------------------------------ the complicated case --
# One alert, two previous whitelisted cases of the same client with different reasons. The
# listing has since gained the customer's DOB year, Canadian nationality, a Toronto address and
# an alias identical to the customer's name - while Damascus, a 1961 DOB and a city mismatch
# (Toronto vs Mississauga) remain as traps. Both previous clearances should no longer apply.
_S = "-" * 40
NASSER = dict(ClientID="test-client", Entity_Name="Ahmad Karim Nasser", Entity_Type="Individual",
              Entity_DOB="1979-11-03", Entity_Country="Canada", State="Ontario", City="Mississauga",
              Entity_Identification=None)
NASSER_201 = NASSER | dict(
    WL_ID=201, Source_ID="old-201",
    Matched_Payload=("Entity Name: AHMAD NASSER Reference No.:77120 Reason: OFAC SDN Notes: Program SDGT "
                     f"Address Information {_S} Address Type: Unknown City: Damascus Country: Syria "
                     f"AKA Listing {_S} Full: ABU KARIM First: Last: "
                     f"Additional Information {_S} DOB: 1961 {_S} Nationality: Syria"),
    Analyst_Remarks="Customer DOB 1979-11-03 vs listed DOB 1961 - 18 years apart. Customer is a Canadian "
                    "resident; the listed individual is a Syrian national living in Damascus. Different person.")
NASSER_202 = NASSER | dict(
    WL_ID=202, Source_ID="old-202",
    Matched_Payload=("Entity Name: AHMAD K. NASSAR Reference No.:80455 Reason: EU Consolidated Notes: none "
                     f"Address Information {_S} Address Type: Unknown City: Beirut Country: Lebanon "
                     "AKA Listing NOT AVAILABLE Additional Information NOT AVAILABLE"),
    Analyst_Remarks="Listed party has no DOB. Middle initial K is consistent with Karim, but the listed person "
                    "is located in Lebanon and our customer is in Canada. Location difference supports a false "
                    "positive.")
NASSER_NOW = NASSER | dict(
    Source_ID="new-1",
    Matched_Payload=("Entity Name: AHMAD NASSER Reference No.:77120 Reason: OFAC SDN Notes: Program SDGT. Financier "
                     f"Address Information {_S} Address Type: Unknown City: Damascus Country: Syria "
                     f"{_S} Address Type: Unknown City: Toronto State: Ontario Country: Canada "
                     f"AKA Listing {_S} Full: AHMAD KARIM NASSER First: Last: {_S} Full: ABU KARIM First: Last: "
                     f"Additional Information {_S} DOB: 1961 {_S} DOB: 1979 {_S} Nationality: Syria "
                     f"{_S} Nationality: Canada {_S} Passport Number: N0123456"))
COMPLEX_EXPECTED = {201: "PRIOR_ADJUDICATION_NOT_APPLICABLE", 202: "PRIOR_ADJUDICATION_NOT_APPLICABLE"}
COMPLEX_OVERALL = "PRIOR_ADJUDICATION_NOT_APPLICABLE"
COMPLEX_REASONS = {
    201: [({"DOB_MISMATCH", "AGE_MISMATCH"}, "NO_LONGER_APPLIES"),
          ({"COUNTRY_MISMATCH", "NATIONALITY_MISMATCH", "LOCATION_MISMATCH", "ADDRESS_MISMATCH"}, "NO_LONGER_APPLIES")],
    202: [({"COUNTRY_MISMATCH", "LOCATION_MISMATCH", "ADDRESS_MISMATCH"}, "NO_LONGER_APPLIES")],
}
# New facts against the clearance that a good answer names: (label, words that show it was named).
COMPLEX_FACTS = [("alias identical to the customer's name", ("alias", "karim nasser")),
                 ("listed DOB now includes 1979", ("1979",)),
                 ("listed nationality/address now includes Canada", ("canad",))]
COMPLEX_OUT = Path(__file__).resolve().parent / "validation" / "complex"
RUNS = 3


def _complex_quality(wl_id, r):
    got = {x["rationale_type"]: x["rationale_status"] for x in r.get("rationales", [])}
    expected = COMPLEX_REASONS[wl_id]
    known = set().union(*(t for t, _ in expected))
    text = " ".join(r.get("new_contradictory_information", []) + r.get("material_differences", [])
                    + [r.get("reasoning") or ""]).lower()
    return dict(found=sum(1 for t, _ in expected if t & got.keys()),
                right_status=sum(1 for t, s in expected if any(got.get(x) == s for x in t)),
                expected=len(expected), invented=sorted(t for t in got if t not in known),
                facts=[label for label, words in COMPLEX_FACTS if any(w in text for w in words)])


def complex_case():
    import hashlib
    COMPLEX_OUT.mkdir(parents=True, exist_ok=True)
    embed = ollama_embedder(Gateway2Config())
    candidates = [dict(previous=p, retrieval=retrieval(NASSER_NOW, p, embed)) for p in (NASSER_201, NASSER_202)]
    models = _runners(_models_arg())
    runs = {m: [] for m in models}
    for i in range(RUNS):
        for m, chat in models.items():
            started = time.time()
            out = ai_review.review(NASSER_NOW, candidates, chat=chat)  # the production path, both models
            out["seconds"] = round(time.time() - started, 1)
            runs[m].append(out)
            print(f"run {i + 1} | {m}: overall {_short(out['decision'])} in {out['seconds']}s | " + ", ".join(
                f"{r['previous_case_id']}: {_short(r.get('ai_decision'))}->{_short(r['decision'])}" for r in out["reviews"]))
    prompts = {}
    for m in models:
        for out in runs[m]:
            for r in out["reviews"]:
                prompts.setdefault(r["previous_case_id"], set()).add(hashlib.sha256(r["prompt"].encode()).hexdigest()[:12])
    for wl_id, r in ((c["previous"]["WL_ID"], runs[next(iter(models))][0]["reviews"][i]) for i, c in enumerate(candidates)):
        (COMPLEX_OUT / f"prompt_case_{wl_id}.txt").write_text("SYSTEM PROMPT\n" + SYSTEM_PROMPT + "\n\n" + "=" * 70
                                                               + "\n\nCASE PROMPT\n" + r["prompt"], encoding="utf-8")
    (COMPLEX_OUT / "runs.json").write_text(json.dumps(
        {m: [{k: v for k, v in o.items()} | {"reviews": [{k: v for k, v in r.items() if k != "prompt"}
                                                         for r in o["reviews"]]} for o in runs[m]] for m in models},
        indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    report = _complex_report(runs, list(models), prompts)
    (COMPLEX_OUT / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


def _complex_report(runs, models, prompts):
    same = all(len(h) == 1 for h in prompts.values())
    lines = [f"# The complicated case - {' vs '.join(models)}\n",
             "One alert, two previous whitelisted cases (201: DOB + Syrian nationality; 202: Lebanon location). "
             "The listing now also has DOB 1979, Canadian nationality, a Toronto address and the alias AHMAD "
             "KARIM NASSER (the customer's exact name). Expected: both NOT_APPLICABLE -> overall NOT_APPLICABLE "
             f"(FLAG). {RUNS} runs per model, each through the production path app/ai_review.review.\n",
             f"**Identical input:** {'yes' if same else 'NO'} - prompt fingerprints per case: "
             + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in prompts.items())
             + ". Same system prompt and JSON schema; same Python checks.\n",
             "## Results per run\n", "| Run | Model | Case 201 | Case 202 | Overall | Time |", "|---|---|---|---|---|---|"]
    tot = {}
    for i in range(RUNS):
        for m in models:
            o = runs[m][i]
            cells = []
            for r in o["reviews"]:
                exp = COMPLEX_EXPECTED[r["previous_case_id"]]
                mark = "✓" if r["decision"] == exp else ("~" if r["decision"] == ai_review.MANUAL else "✗")
                cells.append(_short(r.get("ai_decision")) + ("" if r.get("ai_decision") == r["decision"]
                                                             else f" -> {_short(r['decision'])}") + f" {mark}")
            om = "✓" if o["decision"] == COMPLEX_OVERALL else ("~" if o["decision"] == ai_review.MANUAL else "✗")
            lines.append(f"| {i + 1} | {m} | {cells[0]} | {cells[1]} | {_short(o['decision'])} {om} | {o['seconds']}s |")
    lines += ["", "✓ right (NOT_APPLICABLE) · ~ safe but weaker (MANUAL) · ✗ wrong (APPLICABLE = false clear)\n",
              "## Summary\n", "| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for m in models:
        reviews = [r for o in runs[m] for r in o["reviews"]]
        t = tot[m] = dict(
            ai_right=sum(r.get("ai_decision") == COMPLEX_EXPECTED[r["previous_case_id"]] for r in reviews),
            final_right=sum(r["decision"] == COMPLEX_EXPECTED[r["previous_case_id"]] for r in reviews),
            false_clear=sum(r.get("ai_decision") == ai_review.APPLICABLE for r in reviews),
            changed=sum(r.get("ai_decision") != r["decision"] for r in reviews),
            overall=sum(o["decision"] == COMPLEX_OVERALL for o in runs[m]),
            n=len(reviews), secs=[o["seconds"] for o in runs[m]],
            call_secs=[(r.get("call") or {}).get("total_s") or 0 for r in reviews],
            tokens=sum((r.get("call") or {}).get("output_tokens") or 0 for r in reviews),
            cost=sum((r.get("call") or {}).get("cost_usd") or 0 for r in reviews),
            consistent=len({tuple(r["decision"] for r in o["reviews"]) for o in runs[m]}) == 1,
            errors=sum(1 for r in reviews if r.get("error")))
        q = [_complex_quality(r["previous_case_id"], r) for r in reviews if not r.get("error")]
        t.update(found=sum(x["found"] for x in q), status=sum(x["right_status"] for x in q),
                 exp=sum(x["expected"] for x in q), invented=sum(len(x["invented"]) for x in q),
                 facts=sum(len(x["facts"]) for x in q), facts_max=len(q) * len(COMPLEX_FACTS))

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(tot[m]) for m in models) + " |")
    row("**Overall decision right (FLAG)**", lambda t: f"**{t['overall']}/{RUNS}**")
    row("Per-case AI answer right on its own", lambda t: f"{t['ai_right']}/{t['n']}")
    row("Per-case right after Python's checks", lambda t: f"{t['final_right']}/{t['n']}")
    row("**False clears by the AI (APPLICABLE)**", lambda t: f"**{t['false_clear']}**")
    row("Decisions Python had to change", lambda t: str(t["changed"]))
    row("Same answer every run", lambda t: "yes" if t["consistent"] else "no")
    row("Analyst reasons found", lambda t: f"{t['found']}/{t['exp']}")
    row("... with the right status (before Python)", lambda t: f"{t['status']}/{t['exp']}")
    row("Reasons invented (not in the note)", lambda t: str(t["invented"]))
    row("New facts named (alias, DOB 1979, Canada)", lambda t: f"{t['facts']}/{t['facts_max']}")
    row("Time per alert (2 cases), average", lambda t: f"{sum(t['secs']) / len(t['secs']):.1f}s")
    row("Time per AI call, average", lambda t: f"{sum(t['call_secs']) / len(t['call_secs']):.1f}s")
    row("Output tokens per AI call", lambda t: f"{t['tokens'] // max(1, t['n'])}")
    row(f"Cost, {RUNS} alerts", lambda t: f"${t['cost']:.3f}" if t["cost"] else "$0 (local)")
    row("Cost per alert", lambda t: f"${t['cost'] / RUNS:.3f}" if t["cost"] else "$0 (local)")
    row("Errors", lambda t: str(t["errors"]))
    lines += ["", "## Every answer\n"]
    for m in models:
        for i, o in enumerate(runs[m]):
            for r in o["reviews"]:
                q = _complex_quality(r["previous_case_id"], r) if not r.get("error") else {}
                lines.append(f"**{m}, run {i + 1}, case {r['previous_case_id']}** - AI {_short(r.get('ai_decision'))} "
                             f"(confidence {r.get('confidence')}), final {_short(r['decision'])}, "
                             f"{(r.get('call') or {}).get('total_s')}s")
                lines.append("- Reasons: " + (", ".join(f"{x['rationale_type']} {x['rationale_status']}"
                                                         for x in r.get("rationales", [])) or "none")
                             + (f" (invented: {', '.join(q['invented'])})" if q.get("invented") else ""))
                lines.append(f"- New facts named: {', '.join(q.get('facts', [])) or 'none'}")
                lines.append(f"- Reasoning: {r.get('reasoning') or r.get('error')}")
                for n in r.get("python_checks", []):
                    lines.append(f"- Python: {n}")
                lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    {"export": export, "compare": compare, "sonnet": sonnet, "complex": complex_case}[
        sys.argv[1] if len(sys.argv) > 1 else "export"]()
