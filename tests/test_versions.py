"""Benchmark versions and the ledger (bench/versions.py, bench/ledger.py).

Run: python3 -m unittest discover -s tests -v
"""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import versions  # noqa: E402


class Infer(unittest.TestCase):
    def test_stamped_files_report_themselves(self):
        payload = versions.stamp({"model": "M"}, "toolschema")
        self.assertEqual(versions.infer("anything", payload), ("toolschema", 1, False))

    def test_accuracy_splits_by_thinking_and_budget(self):
        off = {"request": {"enable_thinking": False}, "results": [{"max_tokens": 16384}]}
        capped = {"request": {"enable_thinking": True}, "results": [{"max_tokens": 8192}]}
        raised = {"request": {"enable_thinking": True}, "results": [{"max_tokens": 32768}]}
        self.assertEqual(versions.infer("acc_x", off), ("accuracy", 1, True))
        self.assertEqual(versions.infer("acc_x", capped), ("accuracy_thinking", 1, True))
        self.assertEqual(versions.infer("acc_x", raised), ("accuracy_thinking", 2, True))

    def test_long_test_versions_from_question_set(self):
        self.assertEqual(versions.infer("longhard_a", {"rows": []}), ("longctx_hard", 1, True))
        self.assertEqual(versions.infer("x", {"question_set": 2}), ("longctx_hard", 2, True))

    def test_check_same(self):
        self.assertIsNone(versions.check_same(("a", 1), ("a", 1)))
        self.assertIn("different", versions.check_same(("a", 1), ("a", 2)))


class Registry(unittest.TestCase):
    def test_changelog_ends_at_the_current_version(self):
        for b in versions.BENCHES.values():
            self.assertEqual(b.changelog[-1][0], b.draft or b.version, b.id)

    def test_every_harness_stamps_its_results(self):
        for b in versions.BENCHES.values():
            src = (ROOT / b.tool).read_text()
            self.assertIn("stamp(", src, b.tool)
            ast.parse(src)


class Ledger(unittest.TestCase):
    def test_pages_are_current(self):
        import ledger
        for path, text in ((ROOT / "docs" / "LEDGER.md", ledger.ledger_md(ledger.collect())),
                           (ROOT / "docs" / "BENCHMARKS.md", ledger.benchmarks_md())):
            self.assertEqual(path.read_text(), text,
                             f"{path.name} is stale: run python3 bench/ledger.py")


if __name__ == "__main__":
    unittest.main()
