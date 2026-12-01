"""Tests for taskbench's deterministic flips (docs/METHOD.md, "Deciding").

A task one arm passes on every judged attempt and the other on none is a
signal of its own: pooled McNemar over a saturated task set drowns it, as it
did for hschema-nested in FINDINGS §59.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import taskbench as tb  # noqa: E402


def rows(spec):
    """spec: {task_id: [ok, ok, ...]} with None for an inconclusive attempt."""
    out = []
    for tid, oks in spec.items():
        for rep, ok in enumerate(oks):
            out.append({"id": tid, "cat": "toolcall", "rep": rep,
                        "ok": bool(ok), "ran": ok is not None})
    return out


class FlipTests(unittest.TestCase):

    def test_all_against_none_is_a_flip(self):
        a = rows({"t1": [1] * 5, "t2": [1] * 5})
        b = rows({"t1": [0] * 5, "t2": [1] * 5})
        self.assertEqual(tb.deterministic_flips(a, b), [("t1", "A", 5, 0, 5)])

    def test_either_direction(self):
        a = rows({"t1": [0] * 5})
        b = rows({"t1": [1] * 5})
        self.assertEqual(tb.deterministic_flips(a, b), [("t1", "B", 0, 5, 5)])

    def test_partial_is_not_a_flip(self):
        a = rows({"t1": [1, 1, 1, 0, 0]})
        b = rows({"t1": [0] * 5})
        self.assertEqual(tb.deterministic_flips(a, b), [])

    def test_inconclusive_attempts_do_not_count(self):
        a = rows({"t1": [1, 1, None, 1, 1]})
        b = rows({"t1": [0, 0, 0, None, 0]})
        self.assertEqual(tb.deterministic_flips(a, b), [("t1", "A", 4, 0, 4)])

    def test_one_judged_attempt_is_too_few(self):
        a = rows({"t1": [1, None]})
        b = rows({"t1": [0, None]})
        self.assertEqual(tb.deterministic_flips(a, b), [])


if __name__ == "__main__":
    unittest.main()
