# -*- coding: utf-8 -*-
"""Run validation/clients/test_cases.json through the live API - POST /match/local and/or
POST /match/groq, exactly as an outside caller would - and write results.json and report.md
next to this file.

  python validation/clients/run_test_cases.py [local] [groq]   (default: both)
"""
import json
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
API = "http://127.0.0.1:8000"
ENDPOINTS = {"local": "/match/local", "groq": "/match/groq"}


def run(which):
    cases = json.loads((HERE / "test_cases.json").read_text(encoding="utf-8"))
    results = []
    for c in cases:
        row = dict(case=c["case"], client=c["request"]["ClientID"], tests=c["tests"], expected=c["expected"],
                   expected_rule=c["expected_rule"], source=c["source"])
        for name in which:
            started = time.time()
            r = httpx.post(API + ENDPOINTS[name], json=c["request"], timeout=900)
            wall = round(time.time() - started, 2)
            if r.status_code != 200:
                row[name] = dict(http=r.status_code, error=r.json(), wall_s=wall)
            else:
                res = r.json()[0]
                res.pop("comparison_trace", None)
                row[name] = dict(http=200, wall_s=wall, right=res["disposition"] in c["expected"], **res)
            x = row[name]
            print(f"TC{c['case']} client {row['client']} {name:5}: "
                  + (f"{x['disposition']:6} {x['rule']:34} {x['seconds']:6.1f}s AI {x['ai_seconds']:5.1f}s "
                     f"{'RIGHT' if x['right'] else 'WRONG'} (expected {'/'.join(c['expected'])})"
                     if x["http"] == 200 else f"HTTP {x['http']} {x['error']}"), flush=True)
        results.append(row)
    (HERE / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    run([a for a in sys.argv[1:] if a in ENDPOINTS] or ["local", "groq"])
