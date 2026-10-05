# -*- coding: utf-8 -*-
"""Run a test pack through an endpoint (default fast5v2-gpt-oss-20b-low) and score the FINAL answer.
Usage: python run_pack.py <pack.json> <results-name> [endpoint]
Saves after every call (re-running resumes) to results/<results-name>.json, then prints the score."""
import json
import os
import statistics
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
pack = json.load(open(os.path.join(HERE, sys.argv[1]), encoding="utf-8"))
name = sys.argv[2]
endpoint = sys.argv[3] if len(sys.argv) > 3 else "fast5v2-gpt-oss-20b-low"
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
path = os.path.join(HERE, "results", f"{name}.json")
out = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else dict(endpoint=endpoint, calls=[])
done = {c["key"] for c in out["calls"]}


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


post("http://127.0.0.1:11434/api/generate", {"model": "gpt-oss:20b", "prompt": "", "keep_alive": "30m"}, 900)
for a in pack:
    if a["key"] in done:
        continue
    t = time.time()
    r = post(f"http://YOUR_BRIDGE_HOST:8080/adjudicate/modeltest/{endpoint}", a["body"])
    out["calls"].append(dict(a, wall_s=round(time.time() - t, 2), resp=r))
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

known = [c for c in out["calls"] if c["expected"] != "unknown"]
ok = lambda c: (c["resp"]["disposition"] == "CLEAR") == (c["expected"] == "CLEAR")       # noqa: E731
ai = [c["resp"]["model_test"]["seconds_without_load"] for c in out["calls"] if c["resp"]["model_test"].get("ai_called")]
unk = [c for c in out["calls"] if c["expected"] == "unknown"]
print(f"{len(out['calls'])} alerts | known answer {len(known)}: right {sum(map(ok, known))}, wrong "
      f"{len(known) - sum(map(ok, known))} | unknown {len(unk)}: {sum(c['resp']['disposition'] == 'CLEAR' for c in unk)} CLEAR")
if ai:
    print(f"AI calls {len(ai)}: avg {statistics.mean(ai):.1f}s, max {max(ai):.1f}s, over 5s {sum(t > 5 for t in ai)} | "
          f"Python-decided {len(out['calls']) - len(ai)}")
for c in known:
    if not ok(c):
        m = c["resp"]["model_test"]
        print("  WRONG:", c["key"], c["expected"], "->", c["resp"]["disposition"], c["resp"]["rule_applied"], "|",
              (m.get("ai_reasoning") or "")[:150].encode("ascii", "replace").decode())
