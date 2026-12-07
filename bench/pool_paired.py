#!/usr/bin/env python3
"""Pool several accuracy runs per arm by question id, then read the decision rule.

When a comparison is inconclusive and the suite has more questions, the rule
allows a second run (docs/METHOD.md, Deciding). oMLX samples with a fixed
seed, but a sample of 1,500 is not a superset of a sample of 500, so the two
runs overlap only in part. This pools them: per suite, each question id counts
once, from the first run that has it, and a question is paired when both arms
answered it. The pooled difference, interval and verdict use
`bench/paired_compare.py`'s own functions.

    python3 bench/pool_paired.py --a card_reason_8bit card_reason2_8bit \\
        --b card_reason_q4 card_reason2_q4 --save card_reason_pooled
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import RESULTS, decide, holm, load, paired_interval, run_records, two_sided_binomial  # noqa: E402
from versions import infer  # noqa: E402


def pooled_answers(labels: list[str]) -> tuple[dict[str, dict[str, bool]], dict[str, int]]:
    """suite -> question id -> correct, first run wins; and capped counts per suite."""
    out: dict[str, dict[str, bool]] = {}
    capped: dict[str, int] = {}
    for label in labels:
        for suite, rec in run_records(load(label)).items():
            seen = out.setdefault(suite, {})
            for q in rec.get("question_results") or []:
                if q["id"] not in seen:
                    seen[q["id"]] = bool(q["correct"])
                    if q.get("finish_reason") == "length":
                        capped[suite] = capped.get(suite, 0) + 1
    return out, capped


def versions_of(labels: list[str]) -> set:
    return {(v[0], v[1]) for v in (infer(l if l.startswith("acc_") else "acc_" + l, load(l))
                                   for l in labels) if v}


def pool(a_labels: list[str], b_labels: list[str], delta: float = 2.0) -> dict:
    seen = versions_of(a_labels) | versions_of(b_labels)
    a, cap_a = pooled_answers(a_labels)
    b, cap_b = pooled_answers(b_labels)
    per_suite = {}
    tot_a = tot_b = tot_n = 0
    for suite in sorted(set(a) & set(b)):
        ids = sorted(set(a[suite]) & set(b[suite]))
        only_a = sum(1 for i in ids if a[suite][i] and not b[suite][i])
        only_b = sum(1 for i in ids if b[suite][i] and not a[suite][i])
        per_suite[suite] = {
            "n": len(ids),
            "score_a": round(100 * sum(a[suite][i] for i in ids) / len(ids), 1),
            "score_b": round(100 * sum(b[suite][i] for i in ids) / len(ids), 1),
            "only_a": only_a, "only_b": only_b,
            "p": two_sided_binomial(only_b, only_a + only_b),
            "capped_a": cap_a.get(suite, 0), "capped_b": cap_b.get(suite, 0),
        }
        tot_a += only_a
        tot_b += only_b
        tot_n += len(ids)
    diff, lo, hi = paired_interval(tot_a, tot_b, tot_n)
    adj = holm({s: v["p"] for s, v in per_suite.items()})
    for s, v in per_suite.items():
        v["p_holm"] = round(adj[s], 5)
    return {"a": a_labels, "b": b_labels, "per_suite": per_suite, "n": tot_n,
            "only_a": tot_a, "only_b": tot_b,
            "p": two_sided_binomial(tot_b, tot_a + tot_b),
            "diff": round(diff, 2), "lo": round(lo, 2), "hi": round(hi, 2),
            "verdict": decide(lo, hi, delta), "delta": delta,
            "versions": sorted(f"{i} v{v}" for i, v in seen),
            "version_warning": (f"runs span benchmark versions {sorted(seen)}: not a deciding "
                                f"comparison" if len(seen) > 1 else None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True, help="baseline arm's result labels, first wins")
    ap.add_argument("--b", nargs="+", required=True, help="candidate arm's result labels, first wins")
    ap.add_argument("--delta", type=float, default=2.0)
    ap.add_argument("--save", help="save as results/paired_<name>.json")
    args = ap.parse_args()
    r = pool(args.a, args.b, args.delta)
    print(f"== pooled paired comparison: A={'+'.join(args.a)}  B={'+'.join(args.b)}")
    print(f"  {'suite':<12} {'n':>6} {'A':>6} {'B':>6} {'A only':>7} {'B only':>7} {'capped A/B':>11}")
    for s, v in r["per_suite"].items():
        print(f"  {s:<12} {v['n']:>6} {v['score_a']:>6} {v['score_b']:>6} {v['only_a']:>7} "
              f"{v['only_b']:>7} {v['capped_a']:>5}/{v['capped_b']:<5}")
    print(f"  pooled over {r['n']} questions: {r['only_a']} flips to A, {r['only_b']} to B, "
          f"McNemar p = {r['p']:.5f}")
    print(f"  B - A = {r['diff']:+.2f} points, 95% CI [{r['lo']:+.2f}, {r['hi']:+.2f}]")
    print(f"  verdict: {r['verdict']} (margin +/-{r['delta']:g})")
    print(f"  benchmark versions: {', '.join(r['versions'])}")
    if r["version_warning"]:
        print(f"  VERSION: {r['version_warning']}")
    if args.save:
        p = RESULTS / f"paired_{args.save}.json"
        p.write_text(json.dumps(r, indent=2))
        print(f"  saved -> {p.relative_to(RESULTS.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
