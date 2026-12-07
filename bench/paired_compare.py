#!/usr/bin/env python3
"""Compare two accuracy runs question by question instead of score by score.

    python3 bench/paired_compare.py acc_code_temp07 acc_code_temp03

Suite scores are the wrong instrument for judging a small configuration change.
At 500 samples the standard error on a single score is about 2.2 points, so the
95% interval is roughly +/-4.4, and the interval on the *difference* between two
independent scores is about +/-6.2 -- larger still, because the variances add.
Any change worth making is invisible against that. But both arms answered the
*same* questions, so the arms are paired: the only informative quantity is the
set of questions whose verdict flipped. That is McNemar's test, and it resolves
differences an order of magnitude smaller than the independent-sample bound,
because every question both arms got right and every question both got wrong
carries no information about which arm is better and drops out.

Reads only saved result files, so it never touches the GPU.

The verdict follows docs/METHOD.md ("Deciding"). A p value only says whether a
difference is detectable; between near-identical builds it is "no" almost
every time, and that is no decision. So the pooled difference is reported with
its 95% interval and read against a margin DELTA (2 points): the interval past
+DELTA is better, past -DELTA worse, inside +/-DELTA equivalent, anything else
inconclusive. Per-suite p values are secondary and Holm-adjusted. Arms taken
more than a day apart are flagged: a stored arm screens, it does not decide
(FINDINGS §59).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from versions import check_same, infer  # noqa: E402
DELTA = 2.0          # points; the margin in docs/METHOD.md
SAME_NIGHT_H = 24.0  # arms further apart than this are stored, not paired runs


def load(label: str) -> dict:
    p = RESULTS / f"{label if label.startswith('acc_') else 'acc_' + label}.json"
    if not p.exists():
        raise SystemExit(f"no such result file: {p}")
    return json.loads(p.read_text())


def run_records(payload: dict) -> dict[str, dict]:
    """This run's own record per suite.

    Result files written before the accuracy.py freshness fix can contain the
    whole accumulated history rather than just this run, with the run's own
    records appended last, so take the trailing window.
    """
    suites = list(payload["request"]["benchmarks"])
    tail = payload["results"][-len(suites):]
    return {r["benchmark"]: r for r in tail}


def capped_report(ra: dict, rb: dict, suites) -> dict:
    """Answers each arm lost to the token cap, which score as wrong (§42).

    A cap that cuts one arm's long answers decides a comparison without either
    model being worse at the question: §65's thinking-on reason "lead" was the
    8-bit's 50 capped mmlu_pro answers against 17. Warns when the arms' capped
    counts differ by more than the margin could absorb, here 1% of questions.
    """
    ca = sum(ra[s].get("truncated_count") or 0 for s in suites)
    cb = sum(rb[s].get("truncated_count") or 0 for s in suites)
    n = sum(ra[s].get("total") or 0 for s in suites) or 1
    text = (f"A capped {ca}, B capped {cb} of {n}; capped answers score wrong, so "
            f"read the difference with that in mind (raise --max-tokens)")
    return {"a": ca, "b": cb, "warn": abs(ca - cb) > 0.01 * n, "text": text}


def two_sided_binomial(k: int, n: int) -> float:
    """Exact two-sided p for k successes in n fair Bernoulli trials.

    This is McNemar's exact test: of the n questions that flipped, k went one
    way. Under the null the two arms are equivalent, so each flip is a coin
    toss. Exact rather than chi-squared because n here is often under 25.
    """
    if n == 0:
        return 1.0
    from math import comb

    total = 2**n
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1))
    return min(1.0, 2 * tail / total)


def paired_interval(a_only: int, b_only: int, n: int, z: float = 1.96):
    """B minus A in points, with its paired 95% interval.

    Only discordant questions vary between the arms, so the variance of the
    paired difference is (discordant - net**2 / n) / n**2 (Miller 2024,
    arXiv 2411.00640). Normal approximation; with very few flips it is narrow.
    """
    if n == 0 or a_only + b_only == 0:
        return 0.0, 0.0, 0.0
    net = b_only - a_only
    diff = net / n
    se = math.sqrt(max(a_only + b_only - net * net / n, 0.0)) / n
    return 100 * diff, 100 * (diff - z * se), 100 * (diff + z * se)


def decide(lo: float, hi: float, delta: float = DELTA) -> str:
    """B against A: better, worse, equivalent (inside +/-delta) or inconclusive."""
    if lo > delta:
        return "better"
    if hi < -delta:
        return "worse"
    if -delta < lo and hi < delta:
        return "equivalent"
    return "inconclusive"


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment: secondary tests share one 5% budget."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def hours_apart(pa: dict, pb: dict) -> float | None:
    """Hours between the two runs, or None if either carries no timestamp
    (accuracy results before 2026-12-01 do not)."""
    try:
        ta, tb = (datetime.fromisoformat(x["at"]) for x in (pa, pb))
    except (KeyError, TypeError, ValueError):
        return None
    return abs((tb - ta).total_seconds()) / 3600


def arm_note(hours: float | None) -> str:
    if hours is None:
        return "arm dates unknown: treat as stored arms, screening only"
    if hours > SAME_NIGHT_H:
        return (f"stored arm, {hours:.0f} h apart: screening only; "
                "rerun both arms the same night before deciding")
    return ""


def compare_suite(a: dict, b: dict) -> dict | None:
    qa = {q["id"]: q for q in (a.get("question_results") or [])}
    qb = {q["id"]: q for q in (b.get("question_results") or [])}
    shared = sorted(set(qa) & set(qb))
    if not shared:
        return None

    both = a_only = b_only = neither = 0
    flips_to_b: list[str] = []
    flips_to_a: list[str] = []
    for qid in shared:
        ca, cb = bool(qa[qid].get("correct")), bool(qb[qid].get("correct"))
        if ca and cb:
            both += 1
        elif ca and not cb:
            a_only += 1
            flips_to_a.append(qid)
        elif cb and not ca:
            b_only += 1
            flips_to_b.append(qid)
        else:
            neither += 1

    discordant = a_only + b_only
    return {
        "n_shared": len(shared),
        "both_correct": both,
        "neither_correct": neither,
        "only_a_correct": a_only,
        "only_b_correct": b_only,
        "discordant": discordant,
        "net_to_b": b_only - a_only,
        "score_a": round(100 * (both + a_only) / len(shared), 2),
        "score_b": round(100 * (both + b_only) / len(shared), 2),
        "p_value": round(two_sided_binomial(b_only, discordant), 5),
        "flips_to_a_sample": flips_to_a[:8],
        "flips_to_b_sample": flips_to_b[:8],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_a", help="baseline result label, e.g. acc_code_temp07")
    ap.add_argument("arm_b", help="candidate result label, e.g. acc_code_temp03")
    ap.add_argument("--save", default="", help="save as results/paired_<name>.json")
    ap.add_argument("--delta", type=float, default=DELTA,
                    help=f"equivalence margin in points (default {DELTA})")
    args = ap.parse_args()

    pa, pb = load(args.arm_a), load(args.arm_b)
    ra, rb = run_records(pa), run_records(pb)
    suites = [s for s in ra if s in rb]
    if not suites:
        raise SystemExit(f"no shared suites between {args.arm_a} and {args.arm_b}")

    print(f"== paired comparison: A={args.arm_a}  B={args.arm_b}")
    print(f"   shared suites: {suites}")
    print()
    hdr = (
        f"  {'suite':<16} {'A':>6} {'B':>6} {'A only':>7} {'B only':>7} "
        f"{'net B':>6} {'flips':>6} {'p':>8}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    per_suite: dict[str, dict] = {}
    tot_a = tot_b = tot_n = 0
    for s in suites:
        c = compare_suite(ra[s], rb[s])
        if c is None:
            print(f"  {s:<16} (no per-question data)")
            continue
        per_suite[s] = c
        tot_a += c["only_a_correct"]
        tot_b += c["only_b_correct"]
        tot_n += c["n_shared"]
        print(
            f"  {s:<16} {c['score_a']:>6} {c['score_b']:>6} "
            f"{c['only_a_correct']:>7} {c['only_b_correct']:>7} "
            f"{c['net_to_b']:>+6} {c['discordant']:>6} {c['p_value']:>8}"
        )

    pooled_n = tot_a + tot_b
    pooled_p = two_sided_binomial(tot_b, pooled_n)
    diff, lo, hi = paired_interval(tot_a, tot_b, tot_n)
    decision = decide(lo, hi, args.delta)
    adj = holm({s: c["p_value"] for s, c in per_suite.items()})
    for s, c in per_suite.items():
        c["p_holm"] = round(adj[s], 5)
    hours = hours_apart(pa, pb)
    note = arm_note(hours)
    va = infer(args.arm_a if args.arm_a.startswith("acc_") else "acc_" + args.arm_a, pa)
    vb = infer(args.arm_b if args.arm_b.startswith("acc_") else "acc_" + args.arm_b, pb)
    version_note = check_same(va[:2] if va else None, vb[:2] if vb else None)
    print()
    print("  per suite, secondary (Holm-adjusted p): "
          + ", ".join(f"{s} {c['p_holm']:.3g}" for s, c in per_suite.items()))
    print(f"  pooled over {tot_n} questions: {tot_a} flips to A, {tot_b} to B, "
          f"McNemar p = {pooled_p:.5f}")
    print(f"  B - A = {diff:+.2f} points, 95% CI [{lo:+.2f}, {hi:+.2f}]")
    verdict = {
        "better": f"B is better: the interval is above +{args.delta:g}",
        "worse": f"B is worse: the interval is below -{args.delta:g}",
        "equivalent": f"equivalent within +/-{args.delta:g} points",
        "inconclusive": (f"inconclusive: the interval crosses +/-{args.delta:g}"
                         + (f"; B ahead, interval above 0" if lo > 0 else
                            f"; A ahead, interval below 0" if hi < 0 else "")),
    }[decision]
    print(f"  verdict: {verdict}")
    if note:
        print(f"  NOTE: {note}")
    if version_note:
        print(f"  VERSION: {version_note}")
    capped = capped_report(ra, rb, per_suite)
    if capped["warn"]:
        print(f"  CAPPED: {capped['text']}")

    if args.save:
        payload = {
            "arm_a": args.arm_a,
            "arm_b": args.arm_b,
            "suites": per_suite,
            "pooled": {
                "questions": tot_n,
                "flips_to_a": tot_a,
                "flips_to_b": tot_b,
                "p_value": round(pooled_p, 5),
                "diff": round(diff, 2),
                "ci95": [round(lo, 2), round(hi, 2)],
            },
            "delta": args.delta,
            "decision": decision,
            "hours_apart": None if hours is None else round(hours, 1),
            "verdict": verdict + (f" ({note})" if note else ""),
        }
        out = RESULTS / f"paired_{args.save}.json"
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"  saved -> {out.relative_to(RESULTS.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
