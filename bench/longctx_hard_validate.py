"""The long test's versions compared as instruments, from stored results (FINDINGS §68).

Different versions ask different questions, so nothing pairs across versions:
this reports per version the score per length with its interval, the control,
the kinds scoring above their control, the repeat agreement, and the paired
difference between two models within one version.

    python3 bench/longctx_hard_validate.py
"""
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"

def load(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None

def wilson(k, n):
    if not n: return (0, 0)
    p, z = k / n, 1.96
    c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return round(100*(c-h), 1), round(100*(c+h), 1)

def paired(a, b, skip_control=True):
    """B - A on shared qids: difference in points with a 95% interval."""
    ra = {r["qid"]: r["correct"] for r in a["rows"]}
    rb = {r["qid"]: r["correct"] for r in b["rows"]}
    q = [k for k in ra if k in rb and not (skip_control and k.startswith("0:"))]
    n = len(q); bo = sum(rb[k] and not ra[k] for k in q); ao = sum(ra[k] and not rb[k] for k in q)
    d = (bo - ao) / n; se = math.sqrt(max(0, (bo + ao) - (bo - ao)**2 / n)) / n
    return n, ao, bo, round(100*d, 2), round(100*(d - 1.96*se), 2), round(100*(d + 1.96*se), 2)

def lengths(d):
    out = {}
    for L, v in d["summary"]["by_length"].items():
        out[L] = (v["correct"], v["asked"], round(100*v["correct"]/v["asked"], 1), wilson(v["correct"], v["asked"]))
    return out

def control(d):
    s = d["summary"]
    return (s["control"]["correct"], s["control"]["asked"]) if "control" in s and s["control"]["asked"] else None

def repeat(a, b):
    ra = {r["qid"]: r["correct"] for r in a["rows"]}; rb = {r["qid"]: r["correct"] for r in b["rows"]}
    q = [k for k in ra if k in rb]
    return sum(ra[k] == rb[k] for k in q), len(q)

def kinds_against_control(d):
    s = d["summary"]; out = []
    for k, c in s.get("control_by_kind", {}).items():
        if not c["asked"]: continue
        cr = c["correct"]/c["asked"]
        for L, kk in s["by_length_kind"].items():
            m = kk.get(k)
            if m and m["asked"] and m["correct"]/m["asked"] > cr + 1e-9:
                out.append(f"{k}@{L}: {m['correct']}/{m['asked']} > control {c['correct']}/{c['asked']}")
    return out

v2a, v2b = load("card_long_8bit"), load("card_long_q4")
v3a = load("longhard_v3_8bit")
v4a, v4b, v4q = load("longhard_v4_8bit_a"), load("longhard_v4_8bit_b"), load("longhard_v4_oq4e")
v2ctl = load("longhard_control_facts_only_8bit")
for tag, d in (("v2 8-bit", v2a), ("v2 Qwen4", v2b), ("v3 8-bit", v3a), ("v4 8-bit a", v4a),
               ("v4 8-bit b", v4b), ("v4 Qwen4", v4q)):
    if d: print(f"{tag:11} lengths {lengths(d)}  control {control(d)}")
if v2ctl:
    print("v2 facts-only control", {L: (sum(a for a, b in v['by_kind'].values()), sum(b for a, b in v['by_kind'].values())) for L, v in v2ctl.items()})
print("v2 paired Qwen4 - 8-bit", paired(v2a, v2b))
if v4a and v4q: print("v4 paired Qwen4 - 8-bit a", paired(v4a, v4q))
if v4b and v4q: print("v4 paired Qwen4 - 8-bit b", paired(v4b, v4q))
if v4a and v4b: print("v4 repeat 8-bit a vs b, same outcome", repeat(v4a, v4b), "paired b - a", paired(v4a, v4b, skip_control=False))
for tag, d in (("v3", v3a), ("v4 a", v4a), ("v4 Qwen4", v4q)):
    if d: print(tag, "kinds above control:", kinds_against_control(d) or "none")
