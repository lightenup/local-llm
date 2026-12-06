"""How far each model has come through the evaluation pipeline.

Built read-only from what the harnesses already write, with no list to keep
in sync:

  gate      results/*gate*.json        bench/candidate_gate.py
  accuracy  results/acc_*.json         bench/accuracy.py
  task fit  results/task_*.json        bench/taskbench.py (model-named runs only;
                                       role-named runs depend on the date)
  cards     docs/challenges/*.md       the challenge cards (docs/METHOD.md)
  decision  findings/*.toml status     shipped / on-trial / retired / dead-end

The stepper follows the method's stages (gate, screen, card, decision). A
model with suite or taskbench runs but no challenge card (everything measured
before the method existed on 2026-12-06, and builds only ranked) shows its
screen as partial rather than as never screened.

Where a model has a suite on more than one engine (MLX in-process, or Splash),
the run on the engine it is served on is shown, and any other run is labelled.

A finding names a model by a short id ("Qwen3.8-27B-oQ4e") where the results
use the full one ("Qwen3.8-27B-oQ4e-mtp"); a full id that starts with the
short one is the same model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from findings import models_match

# Below this a suite run is a sample (a timing check), not a measurement.
FULL_RUN = 250
STAGES = ("gate", "screen", "card", "decision")


@dataclass
class SuiteRun:
    benchmark: str
    accuracy: float
    total: int
    truncated: int
    file: str
    # livecodebench only: oMLX 0.7.1rc1 re-prompted the 216 functional problems
    # (FINDINGS §41), so a score before and after the change does not compare
    harness: str | None = None
    engine: str = "mlx"


@dataclass
class Candidate:
    model: str
    gates: list[dict] = field(default_factory=list)
    suites: dict[str, SuiteRun] = field(default_factory=dict)
    samples: int = 0
    tasks: list[str] = field(default_factory=list)
    finding: object = None  # findings.Finding
    roles: list[str] = field(default_factory=list)
    runs: list[SuiteRun] = field(default_factory=list)
    cards: list = field(default_factory=list)  # challenges.Card

    @property
    def served_engine(self) -> str:
        return getattr(self.finding, "engine", None) or "mlx"

    # ---- per-stage state: "pass" | "fail" | "partial" | "none" ----
    def stage(self, name: str) -> str:
        if name == "gate":
            if not self.gates:
                return "none"
            if any(g.get("verdict", "").startswith("PASS") and not g.get("replaces")
                   for g in self.gates):
                return "pass"
            if any(g.get("verdict", "").startswith("PASS") for g in self.gates):
                return "partial"
            return "fail"
        if name == "accuracy":
            return "pass" if self.suites else ("partial" if self.samples else "none")
        if name == "task":
            return "pass" if self.tasks else "none"
        if name == "screen":
            if self.cards:
                return "pass"
            # Measured before the method had a screen: evidence, not a screen.
            return "partial" if (self.suites or self.tasks) else "none"
        if name == "card":
            if not self.cards:
                return "none"
            states = {k.state for k in self.cards}
            if "adopted" in states:
                return "pass"
            if states & {"running", "inconclusive", "pending"}:
                return "partial"
            return "fail"
        if self.roles:
            return "pass"
        status = getattr(self.finding, "status", None)
        return {"shipped": "pass", "retired": "fail", "dead-end": "fail",
                "on-trial": "partial", "open": "partial"}.get(status, "none")

    @property
    def decision(self) -> str:
        if self.roles:
            return "in lineup"
        status = getattr(self.finding, "status", None)
        if status:
            return status
        if self.gates and self.stage("gate") == "fail":
            return "closed at the gate"
        return "open" if self.gates else "not recorded"


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _lcb_harness(questions: list) -> str | None:
    if not questions:
        return None
    return ("current" if any("do not read from stdin" in (q.get("question") or "")
                             for q in questions) else "pre-0.7.1")


def _engine(data: dict) -> str:
    """The engine a result file was measured on; files from before the
    "engine" field were all in-process (bench/engine_info.py engine_tag)."""
    engine = data.get("engine")
    if isinstance(engine, dict):
        return engine.get("engine") or "mlx"
    return (data.get("variant") or {}).get("external_engine") or "mlx"


def _pick_suites(c: Candidate) -> None:
    # one run per suite: the current harness first, then the engine the model
    # is served on, then the larger sample, then the file name (mtimes differ
    # per checkout)
    def rank(x: SuiteRun) -> tuple:
        return (x.harness != "pre-0.7.1", x.engine == c.served_engine, x.total, x.file)
    for run in c.runs:
        prev = c.suites.get(run.benchmark)
        if prev is None or rank(run) > rank(prev):
            c.suites[run.benchmark] = run


def build(results_dir: Path, findings: list, roles: list | None = None,
          cards: list | None = None) -> list[Candidate]:
    by_model: dict[str, Candidate] = {}

    def get(model: str) -> Candidate:
        return by_model.setdefault(model, Candidate(model))

    # bench/candidate_gate.py writes results/<label>.json, and labels vary
    # (gate_flint_*, a18_gate_*, candidate_gate_gemma); a gate record is one
    # with a model id and the architecture check.
    for p in sorted(results_dir.glob("*gate*.json")):
        data = _load(p)
        for r in data if isinstance(data, list) else [data] if isinstance(data, dict) else []:
            if (isinstance(r, dict) and r.get("model_id")
                    and (p.name.startswith("gate_") or "arch_supported" in r)):
                get(r["model_id"]).gates.append({**r, "file": p.name})

    for p in sorted(results_dir.glob("acc_*.json")):
        data = _load(p)
        if not isinstance(data, dict):
            continue
        engine = _engine(data)
        for r in data.get("results") or []:
            if not isinstance(r, dict) or not r.get("model_id") or not r.get("benchmark"):
                continue
            c = get(r["model_id"])
            total = int(r.get("total") or 0)
            if total < FULL_RUN:
                c.samples += 1
                continue
            qs = r.get("question_results") or []
            c.runs.append(SuiteRun(r["benchmark"], float(r.get("accuracy") or 0), total,
                                   sum(1 for q in qs if q.get("finish_reason") == "length"),
                                   p.name,
                                   _lcb_harness(qs) if r["benchmark"] == "livecodebench" else None,
                                   engine))

    for p in sorted(results_dir.glob("task_*.json")):
        data = _load(p)
        model = (data or {}).get("model") if isinstance(data, dict) else None
        if model and "-" in model:  # model-named, not a role
            get(model.split(":", 1)[0]).tasks.append(p.name)

    # The finding naming the model most specifically wins; among equals, a
    # decision (shipped, retired, on-trial) beats a dead-end note about a lever.
    weight = {"shipped": 3, "retired": 3, "on-trial": 3, "open": 2, "dead-end": 1}
    for c in by_model.values():
        best = None
        for f in findings:
            matched = [m for m in f.models if models_match(c.model, m)]
            if matched:
                key = (max(map(len, matched)), weight.get(f.status, 0))
                if best is None or key > best[0]:
                    best = (key, f)
        c.finding = best[1] if best else None
        c.cards = [k for k in cards or [] if k.candidate and models_match(c.model, k.candidate)]
        _pick_suites(c)

    for role in roles or []:
        for c in by_model.values():
            if c.model == role.model:
                c.roles.append(role.role)

    order = {"open": 0, "on-trial": 1, "in lineup": 2, "shipped": 3, "retired": 4,
             "dead-end": 5, "closed at the gate": 6, "not recorded": 7}
    return sorted(by_model.values(), key=lambda c: (order.get(c.decision, 9), c.model.lower()))
