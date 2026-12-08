"""The long test's versions compared as instruments, from stored results (FINDINGS §68).

Different versions ask different questions, so nothing pairs across versions:
this reports per version the score per length with its interval, the control,
the kinds scoring above their control, the repeat agreement, and the paired
difference between two models within one version.

    python3 bench/longctx_hard_validate.py        # v2, v3 and v4 side by side
    python3 bench/longctx_hard_validate.py v5     # v5's four tests
    python3 bench/longctx_hard_validate.py v5g v5 # the 8-bit re-run, Qwen4 from v5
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
def above_control(d, z=2.0):
    """Kinds scoring more than z standard errors above their own control."""
    s = d["summary"]; out = []
    for k, c in s.get("control_by_kind", {}).items():
        for L, kk in s["by_length_kind"].items():
            m = kk.get(k)
            if not (c["asked"] and m and m["asked"]): continue
            pc, pm = c["correct"] / c["asked"], m["correct"] / m["asked"]
            se = math.sqrt(pc*(1-pc)/c["asked"] + pm*(1-pm)/m["asked"]) or 1e-9
            if (pm - pc) / se > z:
                out.append(f"{k}@{L}: {m['correct']}/{m['asked']} against {c['correct']}/{c['asked']}")
    return out


def criteria(tag, qtag=None):
    """The four tests of docs/validation/longctx_hard_<tag>.md.

    `qtag` takes the other model's run from another tag, when only the 8-bit
    was re-run.
    """
    a, b, q = (load(f"longhard_{tag}_8bit_a"), load(f"longhard_{tag}_8bit_b"),
               load(f"longhard_{qtag or tag}_oq4e"))
    runs = {"8-bit a": a, "8-bit b": b, "Qwen4": q}
    for name, d in runs.items():
        if d: print(f"{tag} {name:8} lengths {lengths(d)}  control {control(d)}")
    ok = {}
    if a and b:
        n, _, _, diff, lo, hi = paired(a, b)
        ok[1] = lo <= 0 <= hi and -2.5 <= lo and hi <= 2.5
        same = repeat({"rows": [r for r in a["rows"] if not r["qid"].startswith("0:")]}, b)
        print(f"1 retest b - a: {diff} [{lo}, {hi}] on {n}; same outcome {same[0]}/{same[1]}: "
              f"{'pass' if ok[1] else 'FAIL'}")
    two = []
    for name, d in runs.items():
        if not d: continue
        s = d["summary"]; c = s["control"]["correct"] / s["control"]["asked"]
        below = [L for L, v in s["by_length"].items() if v["correct"] / v["asked"] > c]
        two.append(not below)
        print(f"2 control {name}: {s['control']['correct']}/{s['control']['asked']}, lengths above it: "
              f"{below or 'none'}; kinds >2 SE above control: {above_control(d) or 'none'}")
    ok[2] = all(two) if two else None
    print(f"2 control: {'pass' if ok[2] else 'FAIL'}")
    if q:
        widths = []
        for name, d in (("a", a), ("b", b)):
            if d:
                n, _, _, diff, lo, hi = paired(d, q); widths.append((hi - lo) / 2)
                print(f"3 Qwen4 - 8-bit {name}: {diff} [{lo}, {hi}] on {n}, half-width {(hi - lo) / 2:.2f}")
        ok[3] = all(w <= 2.5 for w in widths)
        print(f"3 resolution: {'pass' if ok[3] else 'FAIL'}")
    caps = []
    for name, d in runs.items():
        if not d: continue
        n = len(d["rows"]); c = sum(1 for r in d["rows"] if r.get("finish_reason") == "length")
        lines = sum(1 for r in d["rows"] if r.get("answer_line"))
        caps.append(c / n <= 0.01)
        print(f"4 capped {name}: {c}/{n} = {100 * c / n:.2f}%; answer lines {lines}/{n}")
    ok[4] = all(caps) if caps else None
    print(f"4 answer budget: {'pass' if ok[4] else 'FAIL'}")
    print(f"criteria: {ok}")


if len(sys.argv) > 1:
    criteria(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    raise SystemExit(0)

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
