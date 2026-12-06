"""Every ```mermaid block in the docs has a themed SVG, and the site inlines it.

Run: python3 -m unittest discover -s tests -v
A failure here means a diagram's source changed: run
`python3 dashboard/diagrams.py render` (Node >= 22) and commit docs/diagrams/.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

import diagrams  # noqa: E402


class Diagrams(unittest.TestCase):
    def test_every_block_has_its_svg(self):
        for doc in diagrams.DOCS:
            for src in diagrams.blocks(doc):
                self.assertIsNotNone(diagrams.inline_svg(src),
                                     f"{doc.name}: no SVG for block {diagrams.key(src)}")

    def test_svgs_follow_the_theme_and_carry_a_title(self):
        for doc in diagrams.DOCS:
            for src in diagrams.blocks(doc):
                svg = diagrams.inline_svg(src)
                self.assertIn("var(--surface)", svg)
                self.assertNotIn("my-svg", svg)
                self.assertIn("<title", svg)

    def test_method_page_inlines_them(self):
        page = (ROOT / "site" / "method.html").read_text()
        n = sum(len(diagrams.blocks(d)) for d in diagrams.DOCS)
        self.assertEqual(page.count('<figure class="diagram">'), n)


if __name__ == "__main__":
    unittest.main()
