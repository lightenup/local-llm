"""Look guards for the generated site, from the 2026-12-06 review.

Run: python3 -m unittest discover -s tests -v
What needs a browser (page width on a phone, clipped labels, axe) is
`bench/site_review.py --check`; these are the parts plain Python can hold.
"""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
sys.path.insert(0, str(ROOT / "dashboard"))

from valuefmt import display_value  # noqa: E402

HEX = re.compile(r'(?:fill|stroke)="#[0-9a-fA-F]{3,6}"')


class Colours(unittest.TestCase):
    def test_charts_take_the_theme_not_fixed_colours(self):
        # The bar chart drew #1a1a1a labels, unreadable in dark mode.
        self.assertEqual(HEX.findall((ROOT / "dashboard" / "charts.py").read_text()), [])

    def test_generated_svgs_follow_the_theme(self):
        page = (SITE / "index.html").read_text()
        for svg in re.findall(r"<svg.*?</svg>", page, re.S):
            self.assertEqual(HEX.findall(svg), [])


class Tables(unittest.TestCase):
    def test_doc_tables_are_wrapped(self):
        # A wide table without a scroll wrapper pushed doc pages past a phone.
        for page in ["method.html", "findings.html", *(p.name for p in SITE.glob("challenge-*.html"))]:
            s = (SITE / page).read_text()
            self.assertEqual(s.count("<table"),
                             len(re.findall(r'<div class="table-wrap">\s*<table', s)), page)

    def test_dashboard_wide_tables_are_wrapped(self):
        s = (SITE / "index.html").read_text()
        for cls in ("cands", "board"):
            for m in re.finditer(rf'<table class="{cls}"', s):
                self.assertIn('<div class="table-wrap">', s[max(0, m.start() - 40):m.start()], cls)


class Values(unittest.TestCase):
    def test_display_formats(self):
        self.assertEqual(display_value(0.734, "score"), ("73.4", "%"))
        self.assertEqual(display_value(261826, "tokens"), ("261,826", "tokens"))
        self.assertEqual(display_value(3556.0, "tok/s"), ("3,556.0", "tok/s"))
        self.assertEqual(display_value("n/a", "score"), ("n/a", "score"))


if __name__ == "__main__":
    unittest.main()
