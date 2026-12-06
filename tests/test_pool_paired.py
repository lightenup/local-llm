"""Tests for bench/pool_paired.py: pooling by question id, first run wins.

Run: python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import pool_paired as pp  # noqa: E402


def run(answers: dict[str, bool]) -> dict:
    return {"request": {"benchmarks": {"mmlu_pro": len(answers)}},
            "results": [{"benchmark": "mmlu_pro", "question_results": [
                {"id": i, "correct": c, "finish_reason": "stop"} for i, c in answers.items()]}]}


RUNS = {
    "a1": run({"q1": True, "q2": True, "q3": False}),
    "a2": run({"q3": True, "q4": True}),        # q3 again: the first run's False wins
    "b1": run({"q1": True, "q2": False, "q3": False}),
    "b2": run({"q3": True, "q4": False, "q5": True}),
}


class Pool(unittest.TestCase):
    def test_first_run_wins_and_unpaired_ids_drop(self):
        with mock.patch.object(pp, "load", lambda label: RUNS[label]):
            r = pp.pool(["a1", "a2"], ["b1", "b2"])
        s = r["per_suite"]["mmlu_pro"]
        self.assertEqual(s["n"], 4)                      # q5 has no A answer
        self.assertEqual((s["only_a"], s["only_b"]), (2, 0))  # q2 and q4
        self.assertEqual(r["verdict"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
