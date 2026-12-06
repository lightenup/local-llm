"""The challenge cards parse, render as pages and are listed on the method page.

Run: python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

import challenges  # noqa: E402


class Cards(unittest.TestCase):
    def test_verdict_takes_the_last_filled_line(self):
        text = ("# Challenge card: X for `fast`\n\n*Written 2026-01-02*\n\n"
                "**Verdict:** inconclusive, so the incumbent keeps it.\n\n"
                "### Result of the addendum\n\n**Verdict:** more questions running.\n")
        self.assertEqual(challenges.verdict_line(text), "more questions running.")

    def test_states(self):
        c = challenges.Card("s", "t", "X", "fast", "2026-01-02", "", ROOT)
        self.assertEqual(c.state, "pending")
        for verdict, state in [("the candidate takes the role", "adopted"),
                               ("inconclusive, so the 8-bit keeps it", "inconclusive"),
                               ("not shown non-inferior, so gemma keeps it", "kept"),
                               ("more questions running", "running")]:
            c.verdict = verdict
            self.assertEqual(c.state, state, verdict)

    def test_every_card_has_a_page_listed_on_the_method_page(self):
        cards = challenges.load_cards(ROOT / "docs" / "challenges")
        method = (ROOT / "site" / "method.html").read_text()
        for c in cards:
            self.assertTrue(c.role, c.stem)
            self.assertTrue((ROOT / "site" / c.page).is_file(), c.page)
            self.assertIn(f'href="{c.page}"', method)


if __name__ == "__main__":
    unittest.main()
