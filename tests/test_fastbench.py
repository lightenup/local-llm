"""Tests for bench/fastbench.py's generated material and scoring, no model needed.

Run: python3 -m unittest discover -s tests -v
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import fastbench as fb  # noqa: E402


class Material(unittest.TestCase):
    def test_deterministic_and_sized(self):
        a, b = fb.build_items(), fb.build_items()
        self.assertEqual([i["id"] for i in a], [i["id"] for i in b])
        self.assertEqual(len({i["id"] for i in a}), len(a))
        self.assertGreaterEqual(len(a), 80)

    def test_explore_answers_hold_in_the_repository_text(self):
        repo = fb.make_repo(random.Random(1))
        text = fb.repo_text(repo)
        for f, path in repo["defs"].items():
            block = text.split(f"# {path}", 1)[1].split("# app/", 1)[0]
            self.assertIn(f"def {f}(item):", block)

    def test_diff_facts_appear_in_the_diff(self):
        spec = fb.make_diff(random.Random(2), 0)
        for _, v in spec["facts"]:
            self.assertIn(v, spec["diff"])

    def test_session_facts_appear_in_the_session(self):
        spec = fb.make_session(random.Random(3), 0)
        for _, v in spec["facts"]:
            self.assertIn(v, spec["text"])


class Score(unittest.TestCase):
    def test_kinds(self):
        self.assertTrue(fb.score({"kind": "path", "expect": "app/db.py"}, "It is in app/db.py.")[0])
        self.assertTrue(fb.score({"kind": "number", "expect": "42"}, "42")[0])
        self.assertTrue(fb.score({"kind": "set", "expect": ["load_order", "merge_batch"]},
                                 "merge_batch, load_order")[0])
        self.assertFalse(fb.score({"kind": "set", "expect": ["load_order", "merge_batch"]},
                                  "load_order")[0])
        self.assertTrue(fb.score({"kind": "max_words", "expect": 5}, "one two three")[0])
        self.assertFalse(fb.score({"kind": "max_words", "expect": 2}, "one two three")[0])
        self.assertTrue(fb.score({"kind": "title", "expect": "billing"}, "Billing pool fix")[0])
        self.assertFalse(fb.score({"kind": "title", "expect": "billing"},
                                  "A rather long title about the billing service bug")[0])

    def test_no_invented_identifiers(self):
        item = {"kind": "no_invented", "expect": ["load_order", "DB_TIMEOUT"]}
        self.assertTrue(fb.score(item, "Renames load_order and raises DB_TIMEOUT.")[0])
        ok, detail = fb.score(item, "Renames load_order and adds retry_policy.")
        self.assertFalse(ok)
        self.assertEqual(detail, "retry_policy")


if __name__ == "__main__":
    unittest.main()
