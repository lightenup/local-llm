#!/usr/bin/env python3
"""A long-context test that can prefer a model: count, sum and chain many facts.

`bench/longctx_quality.py` plants one fact per depth and asks for it back, plus
one two-fact sum. The 8-bit scores 10/10 there to its 262k window and so does
Qwen4-35B-A3B to 1M (FINDINGS §64), so it can reject a candidate but never
prefer one (docs/METHOD.md, Open 2). This asks questions that only a model
holding many facts at once can answer:

  count       how many shipments of one category are in the archive (6 of 24)
  sum         total crates of one category, six quantities added
  max         which shipment carried the most of one category
  chain       a three-hop lookup: shipment -> depot -> forwarded depot -> manager
  correction  a category total where one record is corrected further on, so the
              later fact has to win

The facts are the same 24 shipments, 6 depots with forwards and managers, and 2
corrections at every length; only the filler between them grows, so a length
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
CATEGORIES = ("valve housings", "pump seals", "torque sensors", "filter cartridges")
PER_CATEGORY = 6
DEPOTS = ("Aldwick", "Brenmoor", "Calloway", "Dunmere", "Eastfold", "Fernhill")
MANAGERS = ("Okafor", "Lindqvist", "Marchetti", "Haddad", "Nakamura", "Vasquez")
# Room for a model that explains before it answers; thinking stays off.
MAX_TOKENS = 256


def make_facts(rng: random.Random) -> dict:
    """Shipments, depot forwards and managers, and two corrections."""
    ids = rng.sample(range(100, 1000), len(CATEGORIES) * PER_CATEGORY)
    shipments = []
    for c, cat in enumerate(CATEGORIES):
        # Distinct quantities within a category, so `max` has one answer.
        qtys = rng.sample(range(3, 40), PER_CATEGORY)
        for k in range(PER_CATEGORY):
            shipments.append({
                "id": f"S{ids[c * PER_CATEGORY + k]}",
                "category": cat,
                "qty": qtys[k],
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
    new_qty = corrected["qty"] + rng.choice([-2, 5, 9])
    return {
        "shipments": shipments,
        "forward": dict(zip(DEPOTS, forwards)),
        "manager": managers,
        "correction": {"id": corrected["id"], "category": corrected_cat,
                       "old": corrected["qty"], "new": new_qty},
    }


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
    ships = facts["shipments"]
    corr = facts["correction"]
    by_cat = {cat: [s for s in ships if s["category"] == cat] for cat in CATEGORIES}
    plain = [c for c in CATEGORIES if c != corr["category"]]
    qs = []
    for cat in rng.sample(plain, 2):
        qs.append({"kind": "count", "expected": str(len(by_cat[cat])),
                   "prompt": f"How many separate shipments of {cat} does the archive "
                             f"record? Answer with the number only."})
    for cat in rng.sample(plain, 2):
        qs.append({"kind": "sum", "expected": str(sum(s["qty"] for s in by_cat[cat])),
                   "prompt": f"How many crates of {cat} were delivered in total, "
                             f"across all shipments? Answer with the number only."})
    for cat in rng.sample(plain, 2):
        top = max(by_cat[cat], key=lambda s: s["qty"])
        qs.append({"kind": "max", "expected": top["id"],
                   "prompt": f"Which shipment delivered the most crates of {cat}? "
                             f"Answer with the shipment identifier only."})
    for s in rng.sample(ships, 2):
        final = facts["forward"][s["depot"]]
        qs.append({"kind": "chain", "expected": facts["manager"][final],
                   "prompt": f"Shipment {s['id']} went to a depot that forwards its "
                             f"goods onward. Who manages the depot it is forwarded "
                             f"to? Answer with the surname only."})
    cat = corr["category"]
    total = sum(s["qty"] for s in by_cat[cat]) - corr["old"] + corr["new"]
    qs.append({"kind": "correction", "expected": str(total),
               "prompt": f"Taking every correction in the archive into account, how "
                         f"many crates of {cat} were delivered in total? Answer with "
                         f"the number only."})
    qs.append({"kind": "correction", "expected": str(corr["new"]),
               "prompt": f"After corrections, how many crates did shipment "
                         f"{corr['id']} deliver? Answer with the number only."})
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
    """Exact match on the first number or shipment id, the last manager named."""
    got = got.replace(",", "")
    if expected.isdigit():
        nums = re.findall(r"\d+", got)
        return bool(nums) and nums[0] == expected
    if re.fullmatch(r"S\d+", expected):
        ids = re.findall(r"S\d+", got)
        return bool(ids) and ids[0] == expected
    # A name: the last manager the answer mentions, since a model that reasons
    # aloud names the intermediate depots' managers on the way.
    named = [(got.lower().rfind(m.lower()), m) for m in MANAGERS if m.lower() in got.lower()]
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
               "seed": SEED, "calibration": calib, "rows": rows,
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
