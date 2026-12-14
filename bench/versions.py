#!/usr/bin/env python3
"""Benchmark versions: what each harness measures, and when that changed.

A result is only comparable with another taken on the same version of the same
benchmark (docs/METHOD.md, Deciding). Every harness stamps its results with
`stamp()`, and every comparison tool calls `check_same()`. Results written
before versioning (2026-12-07) have no stamp; `infer()` assigns a version from
what the file already records and marks it inferred, so the ledger never shows
a guess as a fact.

Bump a benchmark's version whenever a change could move a score: the
questions, the scoring, the prompt, the sampling, the answer budget. Add a
changelog line saying what changed and what it still compares with.
`bench/ledger.py` renders this file into docs/BENCHMARKS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Bench:
    id: str
    name: str
    version: int
    tool: str
    changelog: tuple = field(default_factory=tuple)  # (version, date, change)
    # A version under validation: its harness stamps it, but `version` stays
    # the one roles are decided on until the draft is adopted.
    draft: int | None = None


BENCHES: dict[str, Bench] = {b.id: b for b in (
    Bench("accuracy", "oMLX accuracy suites, thinking off", 2, "bench/accuracy.py", (
        (1, "2026-09-05", "oMLX's bundled suites through its accuracy API, thinking off, "
                          "deterministic; the suites' own answer budgets."),
        (2, "2026-12-11", "Adopted 2026-12-12 (backlog D11, §76): through a LiteLLM benchmark entry to the "
                          "served profile, so each arm samples at its model card's "
                          "values, not greedy (accuracy.py --litellm). Not comparable "
                          "with v1."),
    )),
    Bench("accuracy_thinking", "oMLX accuracy suites, thinking on", 3, "bench/accuracy.py", (
        (1, "2026-09-05", "Thinking on, answers capped at 8,192 tokens; a capped answer "
                          "scores wrong."),
        (2, "2026-12-06", "--max-tokens raises the answer budget (reasoner: 32,768). v1 "
                          "understates long thinkers by about 4 points on mmlu_pro (§66): "
                          "do not pair v1 with v2."),
        (3, "2026-12-11", "Adopted 2026-12-12 (backlog D11, §76): as v2, but through a LiteLLM benchmark "
                          "entry to the served thinking profile, at its card's sampling "
                          "(1.0 for Qwen3.8), not greedy. Not comparable with v2."),
    )),
    Bench("taskbench", "taskbench (this stack's jobs)", 1, "bench/taskbench.py", (
        (1, "2026-09-12", "44 tasks with deterministic verifiers: diagrams, tool calls, "
                          "two-turn tool use, Python."),
    )),
    Bench("toolschema", "tool-schema suite", 1, "bench/toolschema.py", (
        (1, "2026-12-06", "60 nested-argument tool calls over eight tools, checked against "
                          "schema and requested values."),
    )),
    Bench("fastbench", "fast's own jobs", 1, "bench/fastbench.py", (
        (1, "2026-12-06", "About 150 checkable items: exploration, diff summaries, "
                          "compaction, titles. Known fault: the title prompt does not ask "
                          "for the title alone (§66)."),
    )),
    Bench("longctx_quality", "long-context retrieval", 1, "bench/longctx_quality.py", (
        (1, "2026-09-06", "Five needles and one two-needle sum per length, through the "
                          "role's profile."),
    )),
    Bench("longctx_hard", "long-context reasoning", 6, "bench/longctx_hard.py", (
        (1, "2026-12-05", "24 shipments; ten questions per length (count, sum, max, chain, "
                          "correction); through the role's profile (§65)."),
        (2, "2026-12-06", "49 questions per length over ten kinds; category sizes vary; "
                          "aggregates use the corrected ledger (§66)."),
        (3, "2026-12-07", "Arithmetic questions (sum, difference, per-depot sum) replaced by "
                          "exhaustive-recall questions scored as sets: they failed on 979 "
                          "tokens of bare facts, so they measured arithmetic, not context. "
                          "Answers at temperature 0 through the bare model with thinking off, "
                          "not the profile's 0.3 sampling, which flipped 18% of answers "
                          "between repeats. A facts-only control per run. 48 shipments and "
                          "two haystacks per length for about 200 questions. Not comparable "
                          "with v1 or v2."),
        (4, "2026-12-07", "Draft, under validation; v3 decides until it is adopted. "
                          "The control keeps the haystack's numbered sections without "
                          "filler; counts dropped; chains answer the forwarded depot and "
                          "its manager; per-category-per-depot lists and two-hop managers "
                          "added; list precision and recall and fact depth recorded. 96 "
                          "shipments, three haystacks, about 600 questions per length. "
                          "Not comparable with v3."),
        (5, "2026-12-07", "Draft \"v4.1\", under validation against criteria written "
                          "before its runs (docs/validation/longctx_hard_v5.md). v4's "
                          "faults fixed: every prompt asks for a final \"Answer:\" line "
                          "and that line is scored, not the last item named; 512-token "
                          "answers; no whole-category "
                          "lists. 192 shipments and 12 depots per haystack, three "
                          "haystacks, about 900 questions per length. Not comparable "
                          "with v4. Superseded 2026-12-11 before its greedy re-run "
                          "finished: primary comparisons move to vendor settings "
                          "(backlog D11); no verdict."),
        (6, "2026-12-11", "Validated against criteria written before its runs "
                          "(docs/validation/longctx_hard_v6.md, §75) and adopted "
                          "2026-12-12 (§76). v5's questions "
                          "through a LiteLLM benchmark entry at the served profile's "
                          "sampling, the vendor card's (backlog D11), not the bare model "
                          "at temperature 0; an answer stopped at the 512-token cap scores "
                          "wrong. Two runs per model. Not comparable with v5. Known "
                          "weakness (§78, backlog D12): the 8-bit's second run beat its "
                          "first in both sessions, +2.30 [+0.76, +3.83] over four runs, "
                          "so a near-tie against the 8-bit is not readable yet."),
    )),
    Bench("throughput", "throughput", 1, "bench/throughput.py", (
        (1, "2026-09-05", "Prefill and decode by prompt length and batch, through oMLX's "
                          "benchmark API."),
    )),
    Bench("candidate_gate", "candidate gate", 1, "bench/candidate_gate.py", (
        (1, "2026-09-13", "Loads, resident cost, a 16k prompt with the lineup loaded (§27)."),
    )),
    Bench("coexist", "coexistence", 1, "bench/coexist.py", (
        (1, "2026-11-12", "Alternating 16k calls across models that must stay resident."),
    )),
    Bench("probe", "streamed serving probe", 1, "bench/mlxserve_gate.py", (
        (1, "2026-12-05", "16k prompt to 512 tokens, streamed, against any OpenAI-style "
                          "server; time to first token, decode, memory."),
    )),
    Bench("kld", "KL against bf16", 1, "bench/kld.py", (
        (1, "2026-11-29", "Top-64 KL over 220,537 tokens against a cached bf16 reference "
                          "(§57)."),
    )),
)}


def stamp(payload: dict, bench_id: str, version: int | None = None) -> dict:
    """Record the benchmark and its version in a result payload, in place.

    `version` is for a harness running a draft or an older version (the
    accuracy suites greedy, without --litellm); it must be one the changelog
    lists, or the draft.
    """
    b = BENCHES[bench_id]
    version = b.version if version is None else version
    if version not in {v for v, *_ in b.changelog} | {b.draft}:
        raise ValueError(f"{bench_id} has no version {version}")
    payload["bench"] = {"id": b.id, "version": version,
                        "stamped": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return payload


def infer(name: str, data) -> tuple[str, int, bool] | None:
    """(bench id, version, inferred) for a result file, or None if it is not one.

    A stamped file reports itself. Older files are recognised by name and
    shape, and given the version their recorded fields imply.
    """
    if isinstance(data, dict) and isinstance(data.get("bench"), dict):
        b = data["bench"]
        return b.get("id"), int(b.get("version", 0)), False
    if isinstance(data, list) and data and isinstance(data[0], dict):
        b = data[0].get("bench")
        if isinstance(b, dict):
            return b.get("id"), int(b.get("version", 0)), False
        if "arch_supported" in data[0] or name.startswith("gate_"):
            return "candidate_gate", 1, True
        return None
    if not isinstance(data, dict):
        return None
    if name.startswith("acc_"):
        if not (data.get("request") or {}).get("enable_thinking"):
            return "accuracy", 1, True
        budgets = [r.get("max_tokens") or 0 for r in data.get("results", []) if isinstance(r, dict)]
        return "accuracy_thinking", 2 if any(b > 8192 for b in budgets) else 1, True
    if name.startswith("task_"):
        suite = data.get("suite")
        return (suite if suite in ("toolschema", "fastbench") else "taskbench"), 1, True
    if "question_set" in data or name.startswith(("longhard_", "card_long_")):
        return "longctx_hard", int(data.get("question_set", 1)), True
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    if name.startswith("longctx_") or ("by_length" in summary and "multihop" in summary):
        return "longctx_quality", 1, True
    if name.startswith("tp_"):
        return "throughput", 1, True
    if "summary" in data and isinstance(data["summary"], dict) and "coexists" in data["summary"]:
        return "coexist", 1, True
    if "calls" in data and "base" in data:
        return "probe", 1, True
    if name.startswith("kld_") and "reference" in data:
        return "kld", 1, True
    return None


def check_same(a: tuple[str, int] | None, b: tuple[str, int] | None) -> str | None:
    """A warning when two arms of a comparison ran different benchmark versions."""
    if a and b and a != b:
        return (f"the arms ran different benchmark versions ({a[0]} v{a[1]} against "
                f"{b[0]} v{b[1]}): not a deciding comparison")
    return None
