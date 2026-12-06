#!/usr/bin/env python3
"""A long-context test that can prefer a model: count, sum and chain many facts.

`bench/longctx_quality.py` plants one fact per depth and asks for it back, plus
one two-fact sum. The 8-bit scores 10/10 there to its 262k window and so does
Qwen4-35B-A3B to 1M (FINDINGS §64), so it can reject a candidate but never
prefer one (docs/METHOD.md, Open 2). This asks about fifty questions per length that only a model holding many
facts at once can answer: counts, totals, largest and smallest per category,
per-depot counts and totals, which depot took the most of a category,
differences between category totals, three-hop chains (shipment -> depot ->
forwarded depot -> manager), and the corrected quantity. Every aggregate uses
the ledger after its correction, and every prompt says so. Extra questions
cost about a second each once the first has paid the prefill, so the count is
there for statistical power (docs/METHOD.md, long role spec: at least 50).

The facts are the same 24 shipments, 6 depots with forwards and managers, and a
correction at every length; only the filler between them grows, so a length
that fails is a length where dilution beat the model. Facts are spread evenly
from 2% to 98% depth. The seed fixes facts and questions per length, so two
models run on the same haystack can be paired question by question
(`compare`).

Haystack sizing, the prefix cache and the request path are longctx_quality's:
one haystack per length, the first question pays the prefill, the rest are
cache hits, every request records cached_tokens.

    python3 bench/longctx_hard.py run --model Qwen3.8-27B-8bit:qwen-long \\
        --lengths 131072 262144 --label longhard_8bit
    python3 bench/longctx_hard.py compare longhard_8bit longhard_oq4e
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx_quality as lq  # noqa: E402
from engine_info import engine_snapshot, engine_tag  # noqa: E402
from omlx_client import Omlx, OmlxError  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261205
# 1: ten questions per length (FINDINGS §65). 2: about fifty.
QUESTION_SET = 2
CATEGORIES = ("valve housings", "pump seals", "torque sensors", "filter cartridges")
PER_CATEGORY = 6  # on average; sizes vary per category
DEPOTS = ("Aldwick", "Brenmoor", "Calloway", "Dunmere", "Eastfold", "Fernhill")
MANAGERS = ("Okafor", "Lindqvist", "Marchetti", "Haddad", "Nakamura", "Vasquez")
# Room for a model that explains before it answers; thinking stays off.
MAX_TOKENS = 256


def make_facts(rng: random.Random) -> dict:
    """Shipments, depot forwards and managers, and one correction."""
    total = len(CATEGORIES) * PER_CATEGORY
    # Category sizes vary (4 to 8, summing to 24), so a count is not guessable.
    while True:
        sizes = [rng.randint(4, 8) for _ in CATEGORIES]
        if sum(sizes) == total and len(set(sizes)) > 1:
            break
    ids = iter(rng.sample(range(100, 1000), total))
    shipments = []
    for cat, size in zip(CATEGORIES, sizes):
        # Distinct quantities within a category, so max and min have one answer.
        for qty in rng.sample(range(3, 40), size):
            shipments.append({
                "id": f"S{next(ids)}",
                "category": cat,
                "qty": qty,
                "depot": rng.choice(DEPOTS),
            })
    rng.shuffle(shipments)
    forwards = list(DEPOTS)
    rng.shuffle(forwards)
    # A derangement: no depot forwards to itself.
    while any(a == b for a, b in zip(DEPOTS, forwards)):
        rng.shuffle(forwards)
    managers = dict(zip(DEPOTS, rng.sample(MANAGERS, len(MANAGERS))))
    corrected_cat = rng.choice(CATEGORIES)
    corrected = rng.choice([s for s in shipments if s["category"] == corrected_cat])
    taken = {s["qty"] for s in shipments if s["category"] == corrected_cat}
    # The corrected quantity stays distinct within its category.
    new_qty = next(corrected["qty"] + d for d in rng.sample([-2, 5, 9, 11, 13], 5)
                   if corrected["qty"] + d not in taken and corrected["qty"] + d > 0)
    return {
        "shipments": shipments,
        "forward": dict(zip(DEPOTS, forwards)),
        "manager": managers,
        "correction": {"id": corrected["id"], "category": corrected_cat,
                       "old": corrected["qty"], "new": new_qty},
    }


def corrected_ledger(facts: dict) -> list[dict]:
    """The shipments as the archive states them once its correction applies."""
    c = facts["correction"]
    return [{**s, "qty": c["new"]} if s["id"] == c["id"] else s for s in facts["shipments"]]


def fact_sentences(facts: dict) -> list[str]:
    """Every fact as one sentence, in archive order (corrections last)."""
    out = [
        f"Shipment {s['id']} delivered {s['qty']} crates of {s['category']} "
        f"to the {s['depot']} depot."
        for s in facts["shipments"]
    ]
    out += [f"The {a} depot forwards all incoming goods to the {b} depot."
            for a, b in facts["forward"].items()]
    out += [f"The {d} depot is managed by {m}." for d, m in facts["manager"].items()]
    rng = random.Random(len(out))
    rng.shuffle(out)
    c = facts["correction"]
    # The correction goes after the original in the archive, so it is appended.
    out.append(f"Correction to the shipment ledger: shipment {c['id']} actually "
               f"delivered {c['new']} crates, not {c['old']}.")
    return out


def build_questions(facts: dict, rng: random.Random) -> list[dict]:
    """About 50 questions, every one needing more than one fact.

    Aggregates use the corrected ledger, and every prompt says so, so the
    correction is part of every total rather than a trick in two questions.
    Questions whose answer would tie are left out.
    """
    ships = corrected_ledger(facts)
    corr = facts["correction"]
    by_cat = {cat: [s for s in ships if s["category"] == cat] for cat in CATEGORIES}
    by_depot = {d: [s for s in ships if s["depot"] == d] for d in DEPOTS}
    apply = " Apply any correction the archive makes."
    num = " Answer with the number only."
    qs = []

    def add(kind: str, expected, prompt: str) -> None:
        qs.append({"kind": kind, "expected": str(expected), "prompt": prompt})

    for cat in CATEGORIES:
        add("count", len(by_cat[cat]),
            f"How many separate shipments of {cat} does the archive record?{num}")
        add("sum", sum(s["qty"] for s in by_cat[cat]),
            f"How many crates of {cat} were delivered in total, across all "
            f"shipments?{apply}{num}")
        add("max", max(by_cat[cat], key=lambda s: s["qty"])["id"],
            f"Which shipment delivered the most crates of {cat}?{apply} Answer "
            f"with the shipment identifier only.")
        add("min", min(by_cat[cat], key=lambda s: s["qty"])["id"],
            f"Which shipment delivered the fewest crates of {cat}?{apply} Answer "
            f"with the shipment identifier only.")
        per_depot = {d: sum(s["qty"] for s in by_depot[d] if s["category"] == cat)
                     for d in DEPOTS}
        best = sorted(per_depot.values(), reverse=True)
        if best[0] > best[1]:
            add("depot-max", max(per_depot, key=per_depot.get),
                f"Which depot received the most crates of {cat} in total?{apply} "
                f"Answer with the depot name only.")
    for d in DEPOTS:
        add("depot-count", len(by_depot[d]),
            f"How many shipments were delivered to the {d} depot?{num}")
        add("depot-sum", sum(s["qty"] for s in by_depot[d]),
            f"How many crates, of all kinds, were delivered to the {d} depot?"
            f"{apply}{num}")
    for a, b in rng.sample([(a, b) for a in CATEGORIES for b in CATEGORIES if a < b], 4):
        diff = abs(sum(s["qty"] for s in by_cat[a]) - sum(s["qty"] for s in by_cat[b]))
        add("difference", diff,
            f"What is the difference between the total crates of {a} and the "
            f"total crates of {b}?{apply} Give the positive difference.{num}")
    for s in rng.sample(ships, 12):
        add("chain", facts["manager"][facts["forward"][s["depot"]]],
            f"Shipment {s['id']} went to a depot that forwards its goods onward. "
            f"Who manages the depot it is forwarded to? Answer with the surname only.")
    add("correction", corr["new"],
        f"After corrections, how many crates did shipment {corr['id']} deliver?{num}")
    return qs


def build_haystack(target_chars: int, sentences: list[str]) -> str:
    """longctx_quality's numbered filler, with the facts spread from 2% to 98%.

    Several facts can share a section; they are prepended in order. The last
    section is padded to hit the character budget and holds no fact.
    """
    n = lq.SECTIONS
    headers = sum(len(f"[section {i}]\n") for i in range(n))
    body = target_chars - headers - 2 * (n - 1) - sum(len(s) + 1 for s in sentences)
    reps = max(1, body // (n * len(lq.FILLER)))
    planted: dict[int, list[str]] = {}
    for i, s in enumerate(sentences):
        depth = 0.02 + 0.96 * i / max(1, len(sentences) - 1)
        idx = min(n - 2, round(depth * (n - 1)))
        planted.setdefault(idx, []).append(s)
    blocks = [" ".join(planted.get(i, [])) + (" " if i in planted else "")
              + lq.FILLER * reps for i in range(n)]

    def assemble(bs: list[str]) -> str:
        return "\n\n".join(f"[section {i}]\n{b}" for i, b in enumerate(bs))

    text = assemble(blocks)
    deficit = target_chars - len(text)
    if deficit > 0:
        blocks[-1] += (lq.FILLER * (deficit // len(lq.FILLER) + 1))[:deficit]
        text = assemble(blocks)
    return text


def score(expected: str, got: str) -> bool:
    """Exact match on the answer: the number, shipment id or name given last.

    A bare answer is its only token. A model that shows its working ends on the
    answer, so the last number, id or name in a longer reply is the one scored.
    """
    got = got.replace(",", "").strip()
    if expected.isdigit():
        nums = re.findall(r"\d+", got)
        return bool(nums) and nums[-1] == expected
    if re.fullmatch(r"S\d+", expected):
        ids = re.findall(r"S\d+", got)
        return bool(ids) and ids[-1] == expected
    # A name: the last manager the answer mentions, since a model that reasons
    # aloud names the intermediate depots' managers on the way.
    names = MANAGERS if expected in MANAGERS else DEPOTS
    named = [(got.lower().rfind(m.lower()), m) for m in names if m.lower() in got.lower()]
    return bool(named) and max(named)[1] == expected


def run_length(o: Omlx, model: str, target: int, calib: dict) -> list[dict]:
    rng = random.Random(SEED + target)
    facts = make_facts(rng)
    questions = build_questions(facts, rng)
    sentences = fact_sentences(facts)
    reserve = MAX_TOKENS + lq.SAFETY_TOKENS
    prompt_target = target - reserve
    haystack = build_haystack(lq.chars_for(calib, prompt_target), sentences)
    prefix = lq.make_prefix(haystack)
    print(f"\n== target {target} tok ({len(haystack)} chars, {len(sentences)} facts, "
          f"{len(questions)} questions), aiming at {prompt_target} prompt tokens")
    rows = []
    for i, q in enumerate(questions):
        r = lq.ask(o, model, prefix, q["prompt"], MAX_TOKENS)
        got = r["text"].strip()
        ok = bool(r["ok"]) and score(q["expected"], got)
        rows.append({"target_tokens": target, "qid": f"{target}:{i}", "kind": q["kind"],
                     "expected": q["expected"], "got": got, "correct": ok,
                     "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                     "wall_s": r["wall_s"], "error": r["error"]})
        print(f"   {q['kind']:<10} {'PASS' if ok else 'FAIL'} want={q['expected']:<10} "
              f"prompt={r['prompt_tokens']} cached={r['cached_tokens']} {r['wall_s']}s "
              f"-> {got[:30]!r}" + (f" | {r['error']}" if r["error"] else ""))
    return rows


def summarize(rows: list[dict]) -> dict:
    out: dict = {"by_length": {}, "by_kind": {}}
    for key, field in (("by_length", "target_tokens"), ("by_kind", "kind")):
        for v in sorted({r[field] for r in rows}, key=str):
            sel = [r for r in rows if r[field] == v]
            out[key][str(v)] = {"correct": sum(r["correct"] for r in sel),
                                "asked": len(sel)}
    out["overall"] = {"correct": sum(r["correct"] for r in rows), "asked": len(rows)}
    out["verified_prompt_tokens"] = {
        str(L): max((r["prompt_tokens"] for r in rows if r["target_tokens"] == L), default=0)
        for L in sorted({r["target_tokens"] for r in rows})}
    return out


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact binomial p on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cmd_run(args) -> int:
    o = Omlx()
    model = args.model
    print(f"== longctx hard on {model}, lengths {args.lengths}")
    calib = lq.calibrate(o, model, [0.5, 0.95])
    rows = []
    for L in args.lengths:
        t0 = time.perf_counter()
        try:
            rows += run_length(o, model, L, calib)
        except (OmlxError, OSError) as e:
            print(f"!! length {L} aborted: {type(e).__name__}: {str(e)[:200]}")
        print(f"   length {L} took {time.perf_counter() - t0:.0f}s")
    payload = {"label": args.label, "model": model,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "seed": SEED, "question_set": QUESTION_SET, "calibration": calib, "rows": rows,
               "summary": summarize(rows),
               "variant": lq.variant_snapshot(o, model),
               "engine": engine_snapshot(o, model.split(":", 1)[0])}
    print(f"   engine={engine_tag(payload)}")
    print(f"\n  {json.dumps(payload['summary']['by_length'])}")
    print(f"  {json.dumps(payload['summary']['by_kind'])}")
    path = ROOT / f"results/{args.label}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"  saved -> {path.relative_to(ROOT)}")
    return 0


def cmd_compare(args) -> int:
    a = {r["qid"]: r for r in json.loads((ROOT / f"results/{args.a}.json").read_text())["rows"]}
    b = {r["qid"]: r for r in json.loads((ROOT / f"results/{args.b}.json").read_text())["rows"]}
    shared = sorted(set(a) & set(b), key=lambda q: (int(q.split(":")[0]), int(q.split(":")[1])))
    print(f"== {args.a} (A) vs {args.b} (B): {len(shared)} shared questions")
    for L in sorted({int(q.split(':')[0]) for q in shared}):
        qs = [q for q in shared if q.startswith(f"{L}:")]
        print(f"   {L:>8}  A {sum(a[q]['correct'] for q in qs)}/{len(qs)}  "
              f"B {sum(b[q]['correct'] for q in qs)}/{len(qs)}")
    only_a = sum(1 for q in shared if a[q]["correct"] and not b[q]["correct"])
    only_b = sum(1 for q in shared if b[q]["correct"] and not a[q]["correct"])
    print(f"   discordant: {only_a} to A, {only_b} to B, exact McNemar p = "
          f"{exact_mcnemar(only_a, only_b):.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--lengths", type=int, nargs="+", default=[131072, 262144])
    r.add_argument("--label", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
