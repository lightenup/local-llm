"""The challenge cards in docs/challenges/, read for the site.

A card (docs/METHOD.md, "The process", step 4) is written before its run and
filled in after. The site renders each one as a page and lists them on the
method page with the verdict, so a reader sees which trials ran under the
method and how they ended without opening the repository.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Card:
    stem: str
    title: str
    candidate: str
    role: str
    written: str
    verdict: str
    path: Path

    @property
    def page(self) -> str:
        return f"challenge-{self.stem}.html"

    @property
    def state(self) -> str:
        """adopted, kept, inconclusive, running or pending, from the verdict line."""
        v = self.verdict.lower()
        if not v:
            return "pending"
        if "takes the role" in v or v.startswith("adopt"):
            return "adopted"
        if "running" in v:
            return "running"
        if "inconclusive" in v:
            return "inconclusive"
        return "kept"


def verdict_line(text: str) -> str:
    """The last **Verdict:** paragraph, joined onto one line; empty if unfilled."""
    found = re.findall(r"^\*\*Verdict:\*\*(.*?)(?:\n\s*\n|\Z)", text, re.M | re.S)
    return " ".join(found[-1].split()) if found else ""


def load_cards(directory: Path) -> list[Card]:
    cards = []
    for p in sorted(directory.glob("*.md")):
        if p.stem.upper() == "TEMPLATE":
            continue
        text = p.read_text()
        title = re.search(r"^# (.+)$", text, re.M)
        title = title.group(1).strip() if title else p.stem
        m = re.match(r"Challenge card: (.+?) for `([^`]+)`", title)
        written = re.search(r"Written (\d{4}-\d{2}-\d{2})", text)
        cards.append(Card(
            stem=p.stem, title=title,
            candidate=m.group(1) if m else "", role=m.group(2) if m else "",
            written=written.group(1) if written else "",
            verdict=verdict_line(text), path=p))
    return cards
