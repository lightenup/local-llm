"""dashboard/candidates.py and dashboard/roles.py on fixture files."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from candidates import build  # noqa: E402
from roles import load_roles  # noqa: E402

CONFIG = """model_list:
  - model_name: Big-8bit:code
    litellm_params:
      model: openai/Big-8bit:code
  - model_name: coder
    litellm_params:
      model: openai/Big-8bit:code
    model_info:
      max_input_tokens: 131072
      description: >-
        Writes and edits code.
        Quality first.
      notes: >-
        Not part of the description.
  - model_name: embed
    litellm_params:
      model: openai/Emb-0.6B
"""


def lcb(model, n, correct, current=True, capped=0):
    q = "Implement the function, do not read from stdin" if current else "Read input from stdin"
    qs = [{"question": q, "finish_reason": "length" if i < capped else "stop"}
          for i in range(n)]
    return {"results": [{"model_id": model, "benchmark": "livecodebench",
                         "accuracy": correct / n, "total": n, "question_results": qs}]}


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        (self.d / name).write_text(json.dumps(data))

    def test_stages_from_files(self):
        self.write("gate_new.json", [{"model_id": "New-4bit", "verdict": "PASS -- coexists"}])
        self.write("acc_new.json", lcb("New-4bit", 500, 362, capped=132))
        self.write("acc_new_eta.json", lcb("New-4bit", 16, 15))
        c = {x.model: x for x in build(self.d, [])}["New-4bit"]
        self.assertEqual([c.stage(s) for s in ("gate", "accuracy", "task", "decision")],
                         ["pass", "pass", "none", "none"])
        self.assertEqual(c.decision, "open")
        run = c.suites["livecodebench"]
        self.assertEqual((run.total, run.truncated, run.harness), (500, 132, "current"))
        self.assertEqual(c.samples, 1)

    def test_gate_pass_only_when_replacing_is_partial(self):
        self.write("gate_a.json", [{"model_id": "M", "verdict": "reject: cannot serve"}])
        self.write("gate_b.json", [{"model_id": "M", "verdict": "PASS", "replaces": "Old"}])
        self.assertEqual(build(self.d, [])[0].stage("gate"), "partial")

    def test_current_harness_preferred_and_old_flagged(self):
        self.write("acc_old.json", lcb("M", 500, 300, current=False))
        self.write("acc_new.json", lcb("M", 500, 400))
        self.assertEqual(build(self.d, [])[0].suites["livecodebench"].harness, "current")
        (self.d / "acc_new.json").unlink()
        self.assertEqual(build(self.d, [])[0].suites["livecodebench"].harness, "pre-0.7.1")

    def test_role_and_finding_decide(self):
        self.write("acc_a.json", lcb("Big-8bit", 500, 300))
        self.write("acc_b.json", lcb("Gone-6bit-mlx", 500, 200))
        (self.d / "c.yaml").write_text(CONFIG)
        roles = load_roles(self.d / "c.yaml")
        gone = SimpleNamespace(models=["Gone-6bit"], status="retired", section=1, title="t")
        by = {c.model: c for c in build(self.d, [gone], roles)}
        self.assertEqual(by["Big-8bit"].decision, "in lineup")
        self.assertEqual(by["Big-8bit"].roles, ["coder"])
        self.assertEqual(by["Gone-6bit-mlx"].decision, "retired")
        self.assertEqual(by["Gone-6bit-mlx"].stage("decision"), "fail")

    def test_role_named_task_runs_are_ignored(self):
        self.write("task_x.json", {"model": "coder"})
        self.write("task_y.json", {"model": "New-4bit:prof"})
        self.assertEqual([c.model for c in build(self.d, [])], ["New-4bit"])


class RolesTests(unittest.TestCase):
    def test_parses_aliases_only(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "c.yaml").write_text(CONFIG)
            roles = load_roles(Path(d) / "c.yaml")
        self.assertEqual([(r.role, r.model, r.profile, r.max_input_tokens) for r in roles],
                         [("coder", "Big-8bit", "code", 131072),
                          ("embed", "Emb-0.6B", None, None)])

    def test_reads_the_description_only(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "c.yaml").write_text(CONFIG)
            roles = load_roles(Path(d) / "c.yaml")
        self.assertEqual([r.description for r in roles],
                         ["Writes and edits code. Quality first.", None])

    def test_every_real_role_states_its_contract(self):
        roles = load_roles(ROOT / "proxy" / "litellm-config.yaml")
        self.assertEqual([r.role for r in roles if not r.description], [])

    def test_real_config_has_the_four_chat_roles(self):
        roles = {r.role for r in load_roles(ROOT / "proxy" / "litellm-config.yaml")}
        self.assertTrue({"coder", "reasoner", "fast", "long"} <= roles)


class CardStages(unittest.TestCase):
    """Screen and card stages read the challenge cards (docs/METHOD.md)."""

    def test_screen_and_card_from_cards(self):
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
        from candidates import Candidate
        from challenges import Card
        c = Candidate("Qwen4-35B-A3B-oQ4e-mtp")
        self.assertEqual((c.stage("screen"), c.stage("card")), ("none", "none"))
        c.cards = [Card("a", "t", "Qwen4-35B-A3B-oQ4e", "fast", "2026-12-06",
                        "not shown non-inferior, so gemma keeps it", Path("."))]
        self.assertEqual((c.stage("screen"), c.stage("card")), ("pass", "fail"))
        c.cards.append(Card("b", "t", "Qwen4-35B-A3B-oQ4e", "reasoner", "2026-12-06",
                            "more questions running", Path(".")))
        self.assertEqual(c.stage("card"), "partial")


if __name__ == "__main__":
    unittest.main()


class ReviewRegressionTests(unittest.TestCase):
    def test_most_specific_finding_wins_regardless_of_order(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "acc_x.json").write_text(json.dumps(lcb("Qwen3.8-27B-oQ4e-mtp", 500, 400)))
            shipped = SimpleNamespace(models=["Qwen3.8-27B-oQ4e"], status="shipped",
                                      section=19, title="ships")
            broad = SimpleNamespace(models=["Qwen3.8-27B"], status="retired",
                                    section=13, title="broad")
            for order in ([shipped, broad], [broad, shipped]):
                self.assertIs(build(d, order)[0].finding, shipped)


def acc(model, bench, n, correct, engine=None, current=True):
    data = lcb(model, n, correct, current) if bench == "livecodebench" else {
        "results": [{"model_id": model, "benchmark": bench, "accuracy": correct / n,
                     "total": n, "question_results": []}]}
    if engine:
        data["engine"] = {"engine": engine}
    return data


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        (self.d / name).write_text(json.dumps(data))

    def test_served_engine_wins_over_file_name(self):
        # "acc_z_splash" sorts after "acc_a_ship"; the MLX run must still win
        self.write("acc_a_ship.json", acc("M", "mmlu_pro", 500, 320))
        self.write("acc_z_splash.json", acc("M", "mmlu_pro", 500, 321, engine="splash"))
        run = build(self.d, [])[0].suites["mmlu_pro"]
        self.assertEqual((run.file, run.engine), ("acc_a_ship.json", "mlx"))

    def test_finding_engine_decides_what_is_served(self):
        self.write("acc_a.json", acc("M", "mmlu_pro", 500, 320))
        self.write("acc_b.json", acc("M", "mmlu_pro", 500, 321, engine="splash"))
        on_splash = SimpleNamespace(models=["M"], status="shipped", section=1, title="t",
                                    engine="splash")
        self.assertEqual(build(self.d, [on_splash])[0].suites["mmlu_pro"].engine, "splash")

    def test_current_harness_beats_served_engine_and_is_labelled(self):
        from render import _candidate_notes
        self.write("acc_old.json", acc("M", "livecodebench", 500, 300, current=False))
        self.write("acc_new.json", acc("M", "livecodebench", 500, 400, engine="splash"))
        self.write("acc_r.json", acc("M", "mmlu_pro", 500, 320))
        self.write("gate_s.json", [{"model_id": "M", "verdict": "PASS",
                                    "engine": {"engine": "splash"}}])
        c = build(self.d, [])[0]
        self.assertEqual(c.suites["livecodebench"].engine, "splash")
        html = _candidate_notes(c, {})
        self.assertEqual(html.count('aria-label="engine">splash</span>'), 1)
        self.assertIn("beside the lineup on splash", html)
        self.assertIn("engine: mlx", html)
