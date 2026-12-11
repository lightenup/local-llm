#!/usr/bin/env python3
"""A long-context test that can prefer a model: count, list and chain many facts.

`bench/longctx_quality.py` plants one fact per depth and asks for it back, plus
one two-fact sum. The 8-bit scores 10/10 there to its 262k window and so does
Qwen4-35B-A3B to 1M (FINDINGS §64), so it can reject a candidate but never
prefer one (docs/METHOD.md, Open 2). This asks about 200 questions per length
that only a model holding many facts at once can answer: counts per category
and depot, the largest and smallest shipment per category, which depot took
the most shipments of a category, exhaustive lists (every shipment of a
category, every shipment to a depot, every depot a category reached, every
category a depot took) scored as sets, three-hop chains (shipment -> depot ->
forwarded depot -> manager), and the corrected quantity.

Version 3 (2026-12-07, bench/versions.py) changed three things after the
controls in §67:
- no arithmetic: sums and differences scored 0 even on 979 tokens of bare
  facts, so they measured adding, not context;
- temperature 0 through the bare model with thinking off: the `qwen-long`
  profile samples at 0.3 and flipped 18% of answers between repeats;
- a facts-only control: the same questions on the facts alone, so each kind
  reads as the drop the filler causes, not as a raw score.

Two haystacks, each with its own 48 shipments, 8 depots with forwards and
managers, and a correction. The facts depend on the haystack, not the length,
so one control per haystack covers every length and a length that fails is a
length where dilution beat the model. Facts are spread evenly from 2% to 98%
depth. Two models run on the same seed pair question by question
(`compare`).

Version 6 (2026-12-11, a draft, docs/validation/longctx_hard_v6.md) asks
v5's questions through a LiteLLM benchmark entry at the served profile's
sampling, the vendor card's (backlog D11), instead of the bare model at
temperature 0. The request carries no sampling fields; the profile's
`force_sampling` decides. An answer that stops at the token cap scores wrong,
as in the accuracy suites: v5 read the whole of a capped narration.

Haystack sizing, the prefix cache and the request path are longctx_quality's:
the first question per haystack pays the prefill, the rest are cache hits,
every request records cached_tokens.

    python3 bench/longctx_hard.py run --model Qwen3.8-27B-8bit:qwen-long \\
        --litellm bench-qwen-long --lengths 131072 262144 --label longhard_v6_8bit_a
    python3 bench/longctx_hard.py compare longhard_v6_8bit_a longhard_v6_q4_a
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
from accuracy import BENCH_KEY_FILE, LITELLM_BENCH_BASE  # noqa: E402
from omlx_client import Omlx, OmlxError  # noqa: E402
from versions import stamp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261207
# 1: ten questions per length (§65). 2: about fifty (§66). 3: about 200, no
# arithmetic, temperature 0, a facts-only control (§67). 4: a draft under
# validation (bench/versions.py), about 600; v3's code is at commit 6eaf866.
# 5 ("v4.1"): a draft, v4's faults fixed and about 900 per length (§68); v4's
# code is at commit 51cea1c. 6: a draft, v5's questions through a LiteLLM
# benchmark entry at the vendor card's sampling (D11), capped answers wrong;
# v5's code is at commit 9c1415c.
QUESTION_SET = 6
HAYSTACKS = 3
CATEGORIES = ("valve housings", "pump seals", "torque sensors", "filter cartridges",
              "bearing assemblies", "gasket kits")
SHIPMENTS = 192
DEPOTS = ("Aldwick", "Brenmoor", "Calloway", "Dunmere", "Eastfold", "Fernhill",
          "Glenholt", "Harrowby", "Ivybridge", "Kelsall", "Langmere", "Morwick")
MANAGERS = ("Okafor", "Lindqvist", "Marchetti", "Haddad", "Nakamura", "Vasquez",
            "Brennan", "Sato", "Adeyemi", "Kowalski", "Fontaine", "Ishikawa")
CHAINS = 128
TWO_HOPS = 64
# Room for a model that explains before it answers, and for a list of twenty
# identifiers; thinking stays off. 256 capped 2% of v4's answers (§68).
MAX_TOKENS = 512
# Answers scored as a set of identifiers or names, not a single token.
SET_KINDS = ("list-depot", "depots-of", "categories-at", "list-cat-depot")


def make_facts(rng: random.Random) -> dict:
    """Shipments, depot forwards and managers, and one correction."""
    # Category sizes vary (24 to 40, summing to 192).
    while True:
        sizes = [rng.randint(24, 40) for _ in CATEGORIES]
        if sum(sizes) == SHIPMENTS and len(set(sizes)) > 2:
            break
    ids = iter(rng.sample(range(100, 1000), SHIPMENTS))
    shipments = []
    for cat, size in zip(CATEGORIES, sizes):
        # Distinct quantities within a category, so max and min have one answer.
        for qty in rng.sample(range(3, 100), size):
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
    # Forty shipments can take every offset, so any free quantity is the fallback.
    new_qty = next((corrected["qty"] + d for d in rng.sample([-2, 5, 9, 11, 13], 5)
                    if corrected["qty"] + d not in taken and corrected["qty"] + d > 0),
                   next(q for q in range(3, 200) if q not in taken))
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
    """About 300 questions per haystack, every one needing more than one fact.

    No question needs arithmetic, and none asks for a count: v3's counts
    failed on bare facts (§67), and a list answered right holds its count.
    None asks for a whole category, which failed on the control (§68).
    Largest and smallest use the corrected ledger, and those prompts say so.
    Questions whose answer would tie are left out. A question about one
    shipment records it, so its fact's depth can be reported.
    """
    ships = corrected_ledger(facts)
    corr = facts["correction"]
    by_cat = {cat: [s for s in ships if s["category"] == cat] for cat in CATEGORIES}
    by_depot = {d: [s for s in ships if s["depot"] == d] for d in DEPOTS}
    apply = " Apply any correction the archive makes."
    num = " Answer with the number only."
    ids = " List the shipment identifiers only, separated by commas."
    qs = []

    def add(kind: str, expected, prompt: str, shipment: str | None = None) -> None:
        if not isinstance(expected, (str, int)):
            expected = ", ".join(sorted(expected))
        qs.append({"kind": kind, "expected": str(expected), "prompt": prompt + ASK_FORMAT,
                   "shipment": shipment})

    for cat in CATEGORIES:
        add("max", max(by_cat[cat], key=lambda s: s["qty"])["id"],
            f"Which shipment delivered the most crates of {cat}?{apply} Answer "
            f"with the shipment identifier only.")
        add("min", min(by_cat[cat], key=lambda s: s["qty"])["id"],
            f"Which shipment delivered the fewest crates of {cat}?{apply} Answer "
            f"with the shipment identifier only.")
        per_depot = {d: sum(1 for s in by_depot[d] if s["category"] == cat) for d in DEPOTS}
        best = sorted(per_depot.values(), reverse=True)
        if best[0] > best[1]:
            add("depot-most", max(per_depot, key=per_depot.get),
                f"Which depot received the most separate shipments of {cat}? "
                f"Answer with the depot name only.")
        # No whole-category list: about 30 identifiers, and v4's 16 already
        # failed on the control (§68).
        add("depots-of", {s["depot"] for s in by_cat[cat]},
            f"Which depots received at least one shipment of {cat}? List the "
            f"depot names only, separated by commas.")
        for d in DEPOTS:
            both = [s["id"] for s in by_depot[d] if s["category"] == cat]
            if both:  # an empty list has nothing to recall
                add("list-cat-depot", both,
                    f"List every shipment of {cat} delivered to the {d} depot.{ids}")
    for d in DEPOTS:
        if not by_depot[d]:
            continue
        add("list-depot", [s["id"] for s in by_depot[d]],
            f"List every shipment delivered to the {d} depot.{ids}")
        add("categories-at", {s["category"] for s in by_depot[d]},
            f"Which kinds of goods did the {d} depot receive? List the kinds "
            f"only, separated by commas.")
    picked = rng.sample(ships, CHAINS + TWO_HOPS)
    for s in picked[:CHAINS]:
        to = facts["forward"][s["depot"]]
        # Both parts must be right: a guessed surname alone is right one time
        # in eight, a guessed depot and surname one time in 64.
        add("chain", f"{to}, {facts['manager'][to]}",
            f"Shipment {s['id']} went to a depot that forwards its goods onward. "
            f"Which depot is it forwarded to, and who manages that depot? Answer "
            f"as: depot name, manager's surname.", s["id"])
    for s in picked[CHAINS:]:
        add("two-hop", facts["manager"][s["depot"]],
            f"Who manages the depot that shipment {s['id']} was delivered to? "
            f"Answer with the surname only.", s["id"])
    add("correction", corr["new"],
        f"After corrections, how many crates did shipment {corr['id']} deliver?{num}",
        corr["id"])
    return qs


def haystack_set(h: int) -> tuple[dict, list[dict], list[str]]:
    """Facts, questions and sentences of haystack h, the same at every length.

    Each question about one shipment gets the depth its shipment's sentence is
    planted at (build_haystack spreads sentences from 2% to 98%).
    """
    rng = random.Random(SEED + h)
    facts = make_facts(rng)
    questions = build_questions(facts, rng)
    sentences = fact_sentences(facts)
    at = {}
    for i, sent in enumerate(sentences):
        m = re.match(r"Shipment (S\d+) ", sent)
        if m:
            at[m.group(1)] = round(0.02 + 0.96 * i / max(1, len(sentences) - 1), 3)
    for q in questions:
        q["depth"] = at.get(q.pop("shipment")) if q.get("shipment") else None
    return facts, questions, sentences


def build_haystack(target_chars: int, sentences: list[str], filler: bool = True) -> str:
    """longctx_quality's numbered filler, with the facts spread from 2% to 98%.

    Several facts can share a section; they are prepended in order. The last
    section is padded to hit the character budget and holds no fact. Without
    filler (the control) only the sections holding facts remain, under the
    same numbers, so the control reads like the haystack less the filler.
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
    if not filler:
        return "\n\n".join(f"[section {i}]\n{' '.join(planted[i])}" for i in sorted(planted))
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


def _names_in(got: str, names) -> list[tuple[int, str]]:
    """(last position, name) for each name the answer mentions, plural or not."""
    low = got.lower()
    out = []
    for n in names:
        stem = n.lower().rstrip("s")
        if stem in low:
            out.append((low.rfind(stem), n))
    return out


ANSWER_LINE = re.compile(r"^[\W_]*answer\s*[:：][*_\s]*(.*)$", re.I | re.M)
ASK_FORMAT = " Reply with one line only, of the form \"Answer: ...\"."


def answer_line(got: str) -> str | None:
    """The content of the last "Answer:" line, or None if the reply has none."""
    found = ANSWER_LINE.findall(got)
    return found[-1].strip() if found else None


def score(expected: str, got: str, kind: str = "") -> bool:
    """Exact match on the answer: the reply's "Answer:" line when it has one.

    Every v5 prompt asks for that line. v4 scored the last item a reply named,
    which credited a reply that stated a wrong answer and corrected itself
    (Qwen4 did so on 112 chains) and penalised one that stated the answer and
    then explained (43 of Qwen4's 72 largest and smallest, §68). The line is
    the reply's own statement of its answer; without it, the rules below read
    the whole reply.

    A single answer is the number, shipment id or name given last: a model that
    shows its working ends on the answer. A list kind is scored as a set: every
    expected item named and nothing else of that type.
    """
    line = answer_line(got)
    if line is not None:
        got = line
    if kind in SET_KINDS:
        want, have = answer_set(expected, got)
        return have == want
    if kind == "chain":
        depot, manager = expected.split(", ")
        return score(depot, got) and score(manager, got)
    got = got.replace(",", "").strip()
    if expected.isdigit():
        found = lambda t: re.findall(r"\d+", t)  # noqa: E731
    elif re.fullmatch(r"S\d+", expected):
        found = lambda t: re.findall(r"S\d+", t)  # noqa: E731
    else:
        names = MANAGERS if expected in MANAGERS else DEPOTS
        found = lambda t: [n for _, n in sorted(_names_in(t, names))]  # noqa: E731
    every = found(got)
    return bool(every) and every[-1] == expected


def answer_set(expected: str, got: str) -> tuple[set, set]:
    """The expected set and the set of that type's items the answer names."""
    got = got.replace(",", " ")
    want = set(expected.split(", "))
    if re.fullmatch(r"S\d+", next(iter(want))):
        return want, set(re.findall(r"S\d+", got))
    names = DEPOTS if next(iter(want)) in DEPOTS else CATEGORIES
    return want, {n for _, n in _names_in(got, names)}


def overlap(expected: str, got: str) -> tuple[float, float]:
    """Precision and recall of a list answer: a near miss against a collapse."""
    line = answer_line(got)
    want, have = answer_set(expected, got if line is None else line)
    hit = len(want & have)
    return (round(hit / len(have), 3) if have else 0.0), round(hit / len(want), 3)


def litellm_client() -> Omlx:
    """A chat client for the LiteLLM benchmark entries (the bench key)."""
    import os
    key = os.environ.get("LITELLM_BENCH_KEY") or BENCH_KEY_FILE.read_text().strip()
    base = os.environ.get("LITELLM_BENCH_BASE", LITELLM_BENCH_BASE)
    return Omlx(base.removesuffix("/v1"), key)


def ask(o: Omlx, model: str, prefix: list[dict], prompt: str) -> dict:
    """One question through a benchmark entry: no sampling fields, the
    served profile decides temperature and thinking (v6, D11)."""
    messages = prefix + [{"role": "user", "content": prompt}]
    try:
        r = o.timed_chat(messages, model=model, max_tokens=MAX_TOKENS,
                         timeout=lq.REQUEST_TIMEOUT)
        return {"ok": True, "text": r["text"], "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"], "wall_s": r["wall_s"],
                "finish_reason": r["finish_reason"], "error": None}
    except Exception as e:  # noqa: BLE001  an unattended run must not die here
        return {"ok": False, "text": "", "prompt_tokens": 0, "cached_tokens": 0,
                "wall_s": 0.0, "finish_reason": None,
                "error": f"{type(e).__name__}: {str(e)[:300]}"}


class Checkpoint:
    """Rows saved after every answer, so a stopped run resumes (D11 step 5).

    The greedy v5 run a stopped partway and left nothing: the JSON was written
    only at the end. `--resume` reads results/<label>.partial.json and skips
    the questions already answered; the file is removed once the run saves.
    """

    def __init__(self, label: str, resume: bool):
        self.path = ROOT / f"results/{label}.partial.json"
        self.rows: dict[str, dict] = {}
        if resume and self.path.exists():
            self.rows = {r["qid"]: r for r in json.loads(self.path.read_text())["rows"]}
            print(f"   resuming: {len(self.rows)} answers from {self.path.name}")

    def add(self, row: dict) -> None:
        self.rows[row["qid"]] = row
        self.path.write_text(json.dumps({"rows": list(self.rows.values())}))

    def done(self) -> None:
        self.path.unlink(missing_ok=True)


CHECKPOINT: Checkpoint | None = None


def scored(r: dict, q: dict, got: str) -> bool:
    """Correct only if the reply finished: v6 scores a capped answer wrong."""
    return (bool(r["ok"]) and r["finish_reason"] != "length"
            and score(q["expected"], got, q["kind"]))


def ask_all(o: Omlx, model: str, prefix: list[dict], questions: list[dict],
            target: int, h: int) -> list[dict]:
    rows = []
    for i, q in enumerate(questions):
        qid = f"{target}:{h}:{i}"
        if CHECKPOINT and qid in CHECKPOINT.rows:
            rows.append(CHECKPOINT.rows[qid])
            continue
        r = ask(o, model, prefix, q["prompt"])
        got = r["text"].strip()
        ok = scored(r, q, got)
        row = {"target_tokens": target, "haystack": h, "qid": f"{target}:{h}:{i}",
               "kind": q["kind"], "expected": q["expected"], "got": got,
               "correct": ok, "depth": q.get("depth"),
               "answer_line": answer_line(got) is not None, "prompt_tokens": r["prompt_tokens"],
                     "cached_tokens": r["cached_tokens"], "wall_s": r["wall_s"],
               "finish_reason": r["finish_reason"], "error": r["error"]}
        if q["kind"] in SET_KINDS:
            row["precision"], row["recall"] = overlap(q["expected"], got)
        rows.append(row)
        if CHECKPOINT:
            CHECKPOINT.add(row)
        print(f"   {q['kind']:<13} {'PASS' if ok else 'FAIL'} want={q['expected'][:24]:<24} "
              f"prompt={r['prompt_tokens']} cached={r['cached_tokens']} {r['wall_s']}s "
              f"-> {got[:30]!r}" + (f" | {r['error']}" if r["error"] else ""))
    return rows


def _answered(target: int, h: int, n: int) -> bool:
    return bool(CHECKPOINT) and all(f"{target}:{h}:{i}" in CHECKPOINT.rows for i in range(n))


def run_control(o: Omlx, model: str) -> list[dict]:
    """Every haystack's questions on its facts alone: target_tokens 0."""
    rows = []
    for h in range(HAYSTACKS):
        _, questions, sentences = haystack_set(h)
        if _answered(0, h, len(questions)):
            rows += [CHECKPOINT.rows[f"0:{h}:{i}"] for i in range(len(questions))]
            continue
        print(f"\n== control, haystack {h}: the haystack's sections without filler, "
              f"{len(questions)} questions")
        rows += ask_all(o, model, lq.make_prefix(build_haystack(0, sentences, filler=False)),
                        questions, 0, h)
    return rows


def run_length(o: Omlx, model: str, target: int, calib: dict) -> list[dict]:
    # The calibration overshoots by up to about 0.2% (456 tokens at 262k on
    # 2026-12-07), which left 56 tokens to answer in; hold back 0.5% more.
    reserve = MAX_TOKENS + lq.SAFETY_TOKENS + target // 200
    prompt_target = target - reserve
    rows = []
    for h in range(HAYSTACKS):
        _, questions, sentences = haystack_set(h)
        if _answered(target, h, len(questions)):
            rows += [CHECKPOINT.rows[f"{target}:{h}:{i}"] for i in range(len(questions))]
            continue
        haystack = build_haystack(lq.chars_for(calib, prompt_target), sentences)
        print(f"\n== target {target} tok, haystack {h} ({len(haystack)} chars, "
              f"{len(sentences)} facts, {len(questions)} questions), aiming at "
              f"{prompt_target} prompt tokens")
        rows += ask_all(o, model, lq.make_prefix(haystack), questions, target, h)
    return rows


def _rate(rows: list[dict]) -> dict:
    return {"correct": sum(r["correct"] for r in rows), "asked": len(rows)}


def summarize(rows: list[dict]) -> dict:
    """Scores by length and kind; the control (length 0) is kept apart.

    `drop` is the control's share correct minus the length's, per kind: what
    the filler cost, with whatever the model gets wrong on bare facts removed.
    """
    control = [r for r in rows if r["target_tokens"] == 0]
    measured = [r for r in rows if r["target_tokens"] != 0]
    lengths = sorted({r["target_tokens"] for r in measured})
    kinds = sorted({r["kind"] for r in rows})
    out: dict = {
        "control": _rate(control),
        "control_by_kind": {k: _rate([r for r in control if r["kind"] == k]) for k in kinds},
        "by_length": {str(L): _rate([r for r in measured if r["target_tokens"] == L])
                      for L in lengths},
        "by_kind": {k: _rate([r for r in measured if r["kind"] == k]) for k in kinds},
        "by_length_kind": {}, "drop": {},
        "overall": _rate(measured),
        # Replies that gave the "Answer:" line the prompt asks for.
        "answer_line": {str(L): sum(1 for r in rows if r["target_tokens"] == L
                                    and r.get("answer_line")) for L in [0, *lengths]},
        # Answers the token budget cut off: a sizing fault, not a wrong answer.
        "capped": {str(L): sum(1 for r in rows if r["target_tokens"] == L
                               and r.get("finish_reason") == "length")
                   for L in [0, *lengths]},
    }
    for L in lengths:
        at = [r for r in measured if r["target_tokens"] == L]
        out["by_length_kind"][str(L)] = {k: _rate([r for r in at if r["kind"] == k])
                                         for k in kinds}
        if control:
            out["drop"][str(L)] = {}
            for k in kinds:
                c, m = out["control_by_kind"][k], out["by_length_kind"][str(L)][k]
                if c["asked"] and m["asked"]:
                    out["drop"][str(L)][k] = round(c["correct"] / c["asked"]
                                                   - m["correct"] / m["asked"], 3)
    # Diagnostics beside the score: where in the window one-shipment questions
    # fail, and how much of each list an answer got.
    bands = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    out["by_depth"], out["list_recall"] = {}, {}
    for L in [0, *lengths]:
        at = [r for r in rows if r["target_tokens"] == L]
        out["by_depth"][str(L)] = {
            f"{lo:.1f}-{hi:.1f}": _rate([r for r in at if r.get("depth") is not None
                                         and lo <= r["depth"] < hi + (hi == 1.0)])
            for lo, hi in bands}
        out["list_recall"][str(L)] = {
            k: round(sum(r["recall"] for r in sel) / len(sel), 3)
            for k in SET_KINDS
            if (sel := [r for r in at if r["kind"] == k and "recall" in r])}
    out["verified_prompt_tokens"] = {
        str(L): max((r["prompt_tokens"] for r in measured if r["target_tokens"] == L),
                    default=0)
        for L in lengths}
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
    global CHECKPOINT
    o = Omlx()
    CHECKPOINT = Checkpoint(args.label, args.resume)
    # --model names the base model (calibration, engine record) and the
    # profile the entry serves (the record); questions go to the entry.
    model, _, profile = args.model.partition(":")
    chat, entry = litellm_client(), args.litellm
    print(f"== longctx hard v{QUESTION_SET} on {model} through {entry} "
          f"(profile {profile or '?'}), lengths {args.lengths}")
    rows = [] if args.no_control else run_control(chat, entry)
    calib = lq.calibrate(o, model, [0.5, 0.95])
    for L in args.lengths:
        t0 = time.perf_counter()
        try:
            rows += run_length(chat, entry, L, calib)
        except (OmlxError, OSError) as e:
            print(f"!! length {L} aborted: {type(e).__name__}: {str(e)[:200]}")
        print(f"   length {L} took {time.perf_counter() - t0:.0f}s")
    payload = {"label": args.label, "model": model,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "seed": SEED, "question_set": QUESTION_SET, "haystacks": HAYSTACKS,
               "request": {"sampling": "served profile (LiteLLM)", "litellm_entry": entry,
                           "max_tokens": MAX_TOKENS, "capped_scores_wrong": True},
               "profile": profile_snapshot(o, model, profile),
               "calibration": calib, "rows": rows,
               "summary": summarize(rows),
               "variant": lq.variant_snapshot(o, model),
               "engine": engine_snapshot(o, model)}
    print(f"   engine={engine_tag(payload)}")
    summ = payload["summary"]
    print(f"\n  control {json.dumps(summ['control'])}")
    print(f"  {json.dumps(summ['by_length'])}")
    print(f"  {json.dumps(summ['by_kind'])}")
    print(f"  drop from control {json.dumps(summ['drop'])}")
    print(f"  capped answers {json.dumps(summ['capped'])}")
    print(f"  answer lines {json.dumps(summ['answer_line'])}")
    print(f"  by depth {json.dumps(summ['by_depth'])}")
    print(f"  list recall {json.dumps(summ['list_recall'])}")
    path = ROOT / f"results/{args.label}.json"
    path.write_text(json.dumps(stamp(payload, "longctx_hard", QUESTION_SET), indent=2))
    print(f"  saved -> {path.relative_to(ROOT)}")
    CHECKPOINT.done()
    return 0


def profile_snapshot(o: Omlx, model: str, profile: str) -> dict:
    """The served profile's settings at run time, for the record."""
    try:
        for p in o.list_profiles(model):
            if profile in (p.get("api_name"), p.get("name")):
                return {"name": p.get("name"), "api_name": p.get("api_name"),
                        "settings": p.get("settings", {})}
    except (OmlxError, OSError, Exception):  # noqa: BLE001
        pass
    return {}


def cmd_compare(args) -> int:
    pa = json.loads((ROOT / f"results/{args.a}.json").read_text())
    pb = json.loads((ROOT / f"results/{args.b}.json").read_text())
    from versions import check_same, infer
    va, vb = infer(args.a, pa), infer(args.b, pb)
    note = check_same(va[:2] if va else None, vb[:2] if vb else None)
    if note:
        print(f"  VERSION: {note}")
    a = {r["qid"]: r for r in pa["rows"]}
    b = {r["qid"]: r for r in pb["rows"]}
    def key(q: str) -> tuple:
        return tuple(int(p) for p in q.split(":"))

    # The control (length 0) is printed but never paired: it is not the test.
    both = sorted(set(a) & set(b), key=key)
    shared = [q for q in both if key(q)[0] != 0]
    print(f"== {args.a} (A) vs {args.b} (B): {len(shared)} shared questions")
    for L in sorted({key(q)[0] for q in both}):
        qs = [q for q in both if key(q)[0] == L]
        print(f"   {'control' if L == 0 else L:>8}  A {sum(a[q]['correct'] for q in qs)}/{len(qs)}  "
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
    r.add_argument("--model", required=True,
                   help="base model and served profile, e.g. Qwen3.8-27B-8bit:qwen-long")
    r.add_argument("--litellm", required=True, metavar="ENTRY",
                   help="the LiteLLM benchmark entry serving that profile (D11)")
    r.add_argument("--lengths", type=int, nargs="+", default=[131072, 262144])
    r.add_argument("--label", required=True)
    r.add_argument("--resume", action="store_true",
                   help="skip questions saved in results/<label>.partial.json")
    r.add_argument("--no-control", action="store_true",
                   help="skip the facts-only control (it costs about two minutes)")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
