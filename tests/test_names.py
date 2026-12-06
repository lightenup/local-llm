"""Every FINDINGS section and backlog item has a short name in docs/NAMES.md.

Run: python3 -m unittest discover -s tests -v
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def registered() -> set[str]:
    text = (ROOT / "docs/NAMES.md").read_text()
    return {m.group(1) for m in re.finditer(r"^\| (§\d+|[A-F]\d+[a-z]?|Open \d+) \|", text, re.M)}


class Names(unittest.TestCase):
    def test_every_findings_section_named(self):
        ids = {f"§{n}" for n in re.findall(r"^## (\d+)\. ", (ROOT / "docs/FINDINGS.md").read_text(), re.M)}
        self.assertEqual(sorted(ids - registered(), key=lambda s: int(s[1:])), [])

    def test_every_backlog_item_named(self):
        ids = set(re.findall(r"^### ([A-F]\d+[a-z]?)\. ", (ROOT / "docs/backlog.md").read_text(), re.M))
        self.assertEqual(sorted(ids - registered()), [])

    def test_every_open_weakness_named(self):
        method = (ROOT / "docs/METHOD.md").read_text()
        block = method.split("## Open", 1)[1]
        ids = {f"Open {n}" for n in re.findall(r"^(\d+)\. ", block, re.M)}
        self.assertEqual(sorted(ids - registered()), [])


if __name__ == "__main__":
    unittest.main()
