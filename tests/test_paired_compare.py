"""Tests for bench/paired_compare.py's decision rule (docs/METHOD.md).

- the paired difference and its 95% interval, from the discordant counts
- four outcomes against a margin delta: better, worse, equivalent, inconclusive
- Holm's step-down adjustment for the per-suite (secondary) p values
- arms run more than a day apart are flagged as stored, not same-night
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import paired_compare as pc  # noqa: E402


class IntervalTests(unittest.TestCase):

    def test_daisy_code_matches_hand_calculation(self):
        # 39 flips to A, 61 to B over 1,164 questions (FINDINGS §59)
        diff, lo, hi = pc.paired_interval(39, 61, 1164)
        self.assertAlmostEqual(diff, 1.89, places=2)
        self.assertAlmostEqual(lo, 0.21, places=2)
        self.assertAlmostEqual(hi, 3.57, places=2)

    def test_no_flips_is_a_point(self):
        self.assertEqual(pc.paired_interval(0, 0, 500), (0.0, 0.0, 0.0))

    def test_symmetric(self):
        d1, lo1, hi1 = pc.paired_interval(10, 30, 1000)
        d2, lo2, hi2 = pc.paired_interval(30, 10, 1000)
        self.assertAlmostEqual(d1, -d2)
        self.assertAlmostEqual(lo1, -hi2)


class DecideTests(unittest.TestCase):

    def test_four_outcomes(self):
        self.assertEqual(pc.decide(2.5, 6.0), "better")
        self.assertEqual(pc.decide(-6.0, -2.5), "worse")
        self.assertEqual(pc.decide(-1.6, 0.3), "equivalent")
        self.assertEqual(pc.decide(0.2, 3.6), "inconclusive")
        self.assertEqual(pc.decide(-3.0, 3.0), "inconclusive")

    def test_margin_is_a_parameter(self):
        self.assertEqual(pc.decide(0.2, 3.6, delta=4), "equivalent")

    def test_touching_the_margin_is_not_inside(self):
        self.assertEqual(pc.decide(-1.0, 2.0), "inconclusive")


class HolmTests(unittest.TestCase):

    def test_step_down(self):
        adj = pc.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)   # monotone: never below c's

    def test_capped_at_one(self):
        self.assertEqual(pc.holm({"a": 0.6, "b": 0.7})["b"], 1.0)


class ArmAgeTests(unittest.TestCase):

    def test_hours_apart(self):
        a = {"at": "2026-11-27T11:00:00+00:00"}
        b = {"at": "2026-11-30T17:00:00+00:00"}
        self.assertAlmostEqual(pc.hours_apart(a, b), 78.0)

    def test_unknown_without_timestamp(self):
        self.assertIsNone(pc.hours_apart({}, {"at": "2026-11-30T17:00:00+00:00"}))

    def test_stored_warning(self):
        self.assertIn("stored", pc.arm_note(78.0))
        self.assertIn("unknown", pc.arm_note(None))
        self.assertEqual(pc.arm_note(3.0), "")


class CappedTests(unittest.TestCase):
    def test_warns_when_one_arm_loses_more_to_the_cap(self):
        a = {"mmlu_pro": {"truncated_count": 50, "total": 500}}
        b = {"mmlu_pro": {"truncated_count": 17, "total": 500}}
        r = pc.capped_report(a, b, ["mmlu_pro"])
        self.assertEqual((r["a"], r["b"]), (50, 17))
        self.assertTrue(r["warn"])

    def test_quiet_when_caps_are_level_or_absent(self):
        a = {"gsm8k": {"truncated_count": 3, "total": 500}}
        b = {"gsm8k": {"total": 500}}
        self.assertFalse(pc.capped_report(a, b, ["gsm8k"])["warn"])


if __name__ == "__main__":
    unittest.main()
