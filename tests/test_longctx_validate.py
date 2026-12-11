"""Tests for bench/longctx_hard_validate.py's v6 criteria (docs/validation/longctx_hard_v6.md).

Run: python3 -m unittest discover -s tests -v
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import longctx_hard_validate as v  # noqa: E402


def run(correct, capped=()):
    """A result file: control 0:0:i all right, one length 1000:0:i as given."""
    rows = [{"qid": f"0:0:{i}", "correct": True, "finish_reason": "stop"}
            for i in range(len(correct))]
    rows += [{"qid": f"1000:0:{i}", "correct": c,
              "finish_reason": "length" if i in capped else "stop"}
             for i, c in enumerate(correct)]
    n, k = len(correct), sum(correct)
    return {"rows": rows, "summary": {
        "control": {"correct": n, "asked": n},
        "by_length": {"1000": {"correct": k, "asked": n}},
        "control_by_kind": {}, "by_length_kind": {}}}


class PairedMeans(unittest.TestCase):
    def test_one_run_each_matches_paired(self):
        a, b = run([True, False, True, False]), run([True, True, False, True])
        n, d, lo, hi = v.paired_means([a], [b])
        self.assertEqual((n, d, lo, hi), v.paired(a, b)[:1] + v.paired(a, b)[3:])

    def test_two_runs_average_per_question(self):
        a1, a2 = run([True, False]), run([False, False])
        b1, b2 = run([True, True]), run([True, True])
        n, d, _, _ = v.paired_means([a1, a2], [b1, b2])
        self.assertEqual((n, d), (2, 75.0))

    def test_drop_and_control_excluded(self):
        a, b = run([True, False, True]), run([True, True, True])
        self.assertEqual(v.paired_means([a], [b], drop={"1000:0:1"})[:2], (2, 0.0))
        self.assertEqual(v.capped([run([True, True], capped={1})]), {"1000:0:1"})


class Judge(unittest.TestCase):
    def judge(self, arms):
        with contextlib.redirect_stdout(io.StringIO()):
            return v.judge6(arms)

    def test_a_clean_separation_passes(self):
        n = 2000
        base = [i % 2 == 0 for i in range(n)]
        flip = [(i % 2 == 0) != (i % 20 in (0, 1)) for i in range(n)]   # 10%, both ways
        good = [True] * n
        ok = self.judge({"8-bit": [run(base), run(flip)],
                         "Qwen4": [run(good), run(good)]})
        self.assertEqual(ok, {1: True, 3: True, 2: True, 5: True, 4: True})

    def test_a_tie_fails_separation_and_a_noisy_retest_fails_resolution(self):
        n = 100
        a = [i % 2 == 0 for i in range(n)]
        b = [i % 2 == 1 for i in range(n)]                          # every answer flips
        ok = self.judge({"8-bit": [run(a), run(b)], "Qwen4": [run(a), run(b)]})
        self.assertFalse(ok[3])
        self.assertFalse(ok[5])

    def test_missing_runs_leave_tests_open(self):
        ok = self.judge({"8-bit": [run([True])], "Qwen4": []})
        self.assertIsNone(ok[1])
        self.assertNotIn(5, ok)


if __name__ == "__main__":
    unittest.main()
