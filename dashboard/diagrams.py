#!/usr/bin/env python3
"""Mermaid diagrams in docs/, drawn as inline SVG that follows the site's theme.

The site is static, offline and JavaScript-free, so a ```mermaid block cannot be
drawn in the browser. GitHub draws the same block natively, so the source stays
in the Markdown and this pre-renders it once with mermaid-cli:

    python3 dashboard/diagrams.py render        # needs Node >= 22 and npx

Each block is stored as docs/diagrams/<sha12>.svg, keyed by a hash of its
source, so a changed diagram has no SVG until it is rendered again
(tests/test_diagrams.py fails on that). Mermaid's own stylesheet fixes its
colours; it is replaced by one that styles Mermaid's classes with the site's
CSS variables (--surface, --border, --text, --secondary, --bg), so the diagram
follows light and dark mode like the rest of the page. `inline_svg()` is what
the Markdown renderer calls.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "docs" / "diagrams"
DOCS = (ROOT / "docs" / "METHOD.md",)
BLOCK = re.compile(r"^```mermaid\n(.*?)\n```", re.M | re.S)

# Rendered with the classic look and plain text labels: the hand-drawn look
# and the stadium shape emit paths of 30,000 characters per node.
# The site's own font and size, so Mermaid sizes each box for the text the
# page will actually draw; a different font at display time clips labels.
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FRONT = ("---\nconfig:\n  look: classic\n  theme: base\n"
         f"  themeVariables:\n    fontFamily: \"{FONT}\"\n    fontSize: 15px\n"
         "  flowchart:\n    htmlLabels: false\n    curve: basis\n"
         "    wrappingWidth: 240\n    padding: 16\n---\n")


def key(source: str) -> str:
    """The source and the render settings: changing either needs a new render."""
    return hashlib.sha256((FRONT + source.strip()).encode()).hexdigest()[:12]


def theme_css(sid: str) -> str:
    s = f"#{sid}"
    return (
        f"<style>{s}{{font-family:{FONT};font-size:15px;max-width:100%;height:auto}}"
        f"{s} text,{s} tspan,{s} span,{s} p{{fill:var(--text);color:var(--text)}}"
        # Labels are HTML inside foreignObject: the page's own p and div rules
        # (margins, max-width, line-height) would push them out of their boxes.
        # Drawn a touch smaller than the 15px Mermaid measured, and allowed to
        # overflow, so a browser font slightly wider than the renderer's never
        # clips the last letter.
        f"{s} p{{margin:0!important;max-width:none!important;line-height:1.5;font-size:14.4px}}"
        f"{s} foreignObject{{overflow:visible}}"
        f"{s} foreignObject div{{line-height:1.5;font-size:14.4px}}"
        f"{s} .node rect,{s} .node polygon,{s} .node circle,{s} .node path"
        f"{{fill:var(--surface)!important;stroke:var(--border)!important;stroke-width:1.2px}}"
        f"{s} .flowchart-link,{s} .edgePath path,{s} path.path"
        f"{{stroke:var(--secondary)!important;stroke-width:1.2px;fill:none}}"
        f"{s} marker path,{s} .marker,{s} .arrowheadPath"
        f"{{fill:var(--secondary)!important;stroke:var(--secondary)!important}}"
        f"{s} .edgeLabel rect,{s} .labelBkg{{fill:var(--bg)!important;opacity:1}}"
        f"{s} .edgeLabel,{s} .edgeLabel p,{s} .edgeLabel span"
        f"{{background-color:var(--bg)!important;color:var(--secondary)}}"
        f"{s} .edgeLabel text,{s} .edgeLabel tspan{{fill:var(--secondary)}}</style>"
    )


def theme(svg: str, sid: str) -> str:
    """Swap Mermaid's styles for the site's, with ids unique to this diagram."""
    svg = re.sub(r"<\?xml[^>]*>\s*", "", svg)
    svg = svg.replace("my-svg", sid)
    svg = re.sub(r"<style>.*?</style>", "", svg, flags=re.S)
    svg = re.sub(r'\sstyle="[^"]*(?:fill|stroke)[^"]*"', "", svg)
    svg = re.sub(r'<svg([^>]*?)\sstyle="[^"]*"', r"<svg\1", svg)
    svg = re.sub(r"(<svg[^>]*>)", r"\1" + theme_css(sid), svg, count=1)
    return svg


def blocks(path: Path) -> list[str]:
    return [m.group(1) for m in BLOCK.finditer(path.read_text())]


def inline_svg(source: str) -> str | None:
    """The stored SVG for a block, or None when it has not been rendered."""
    p = STORE / f"{key(source)}.svg"
    return p.read_text() if p.is_file() else None


def render_one(source: str) -> Path:
    sid = f"mmd-{key(source)}"
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "in.mmd", Path(d) / "out.svg"
        src.write_text(FRONT + source.strip() + "\n")
        subprocess.run(["npx", "--yes", "@mermaid-js/mermaid-cli", "-i", str(src),
                        "-o", str(out), "-b", "transparent"], check=True,
                       capture_output=True, timeout=600)
        STORE.mkdir(parents=True, exist_ok=True)
        dest = STORE / f"{key(source)}.svg"
        dest.write_text(theme(out.read_text(), sid))
    return dest


def main() -> int:
    if sys.argv[1:] != ["render"]:
        print(__doc__)
        return 2
    wanted = {key(b): b for doc in DOCS for b in blocks(doc)}
    for k, src in wanted.items():
        dest = STORE / f"{k}.svg"
        if dest.is_file():
            print(f"  {k} up to date")
            continue
        print(f"  {k} rendered -> {render_one(src).relative_to(ROOT)}")
    for old in STORE.glob("*.svg"):
        if old.stem not in wanted:
            old.unlink()
            print(f"  {old.stem} removed (no longer in the docs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
