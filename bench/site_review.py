#!/usr/bin/env python3
"""Screenshot and check every page of site/, light and dark, desktop and phone.

The unit tests check the site's structure (one h1, landmarks, no dead links,
token contrast) but not how it looks; four faults that only a screenshot shows
turned up in one day (a class collision that split a table, clipped diagram
labels, a squeezed column, bold text that did not render). This captures every
page and measures what can be measured in the browser, so a look review starts
from evidence:

  screenshots   each page x light/dark x desktop (1300 px) / phone (390 px),
                full page (capped), plus close-ups of key components, and one
                contact sheet per page with both themes side by side
  checks        page wider than the viewport; elements overflowing without a
                scroll container; clipped text, including diagram labels;
                smallest font; tap targets under 24 px on the phone; tables
                wider than their column without a wrapper; an axe-core scan
                (WCAG 2 A/AA, run offline from a cached copy); page weight

    uv run --python 3.12 --with playwright --with pillow \\
        python bench/site_review.py                 # results/site_review/<date>/
    ... python bench/site_review.py --check         # exit 1 on a hard failure

Needs Playwright's Chromium (cached by the Playwright browser tool) and, for
the axe scan, npm once to fetch axe-core into ~/.cache/local-llm/axe. Without
npm the scan is skipped and the report says so. Output is untracked.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import subprocess
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
OUT = ROOT / "results" / "site_review"
AXE_DIR = Path.home() / ".cache" / "local-llm" / "axe"
DEVICES = {"desktop": (1300, 900), "phone": (390, 844)}
THEMES = ("light", "dark")
MAX_SHOT = 9000  # px; findings.html is far taller than that
# Accepted on 2026-12-06, each with its reason, so --check fails only on
# something new. Remove an entry when it is fixed.
KNOWN = {
    ("index.html", "axe color-contrast"):
        "the owner deferred the faded not-run suite cards (review item R5)",
    ("running.html", "axe meta-refresh"):
        "the local live page reloads itself every 60 s by design; untracked",
    ("running.html", "page too wide"):
        "4 px from screen-reader-only spans on the local live page; untracked",
}
COMPONENTS = {
    "index.html": [".roles", "#pipeline", "#candidates", "#board", "figure.chart",
                   "#benchmarks"],
    "method.html": ["figure.diagram >> nth=0", "figure.diagram >> nth=1",
                    "table.cardlist", ".toc"],
    "findings.html": [".table-wrap >> nth=0", ".toc"],
}

CHECKS_JS = r"""
() => {
  const vw = window.innerWidth;
  const path = el => {
    const bits = [];
    for (let e = el; e && e !== document.body && bits.length < 4; e = e.parentElement) {
      let s = e.tagName.toLowerCase();
      if (e.id) { s += '#' + e.id; bits.unshift(s); break; }
      if (e.classList.length) s += '.' + [...e.classList].slice(0, 2).join('.');
      bits.unshift(s);
    }
    return bits.join(' > ');
  };
  const scrolls = e => {
    for (let a = e; a; a = a.parentElement) {
      const o = getComputedStyle(a).overflowX;
      if (o === 'auto' || o === 'scroll') return true;
      if (a.matches && a.matches('pre, .table-wrap, figure.diagram, svg')) return true;
    }
    return false;
  };
  const visible = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const all = [...document.querySelectorAll('body *')].filter(visible);

  const overflow = [];
  for (const e of all) {
    if (e.scrollWidth > e.clientWidth + 2 && e.clientWidth > 0 && !scrolls(e.parentElement)) {
      const o = getComputedStyle(e).overflowX;
      if (o !== 'auto' && o !== 'scroll')
        overflow.push({el: path(e), client: e.clientWidth, scroll: e.scrollWidth});
    }
  }
  const clipped = [];
  for (const e of all) {
    const cs = getComputedStyle(e);
    if ((cs.overflowX === 'hidden' || cs.overflowY === 'hidden' || cs.textOverflow === 'ellipsis')
        && (e.scrollWidth > e.clientWidth + 2 || e.scrollHeight > e.clientHeight + 2)
        && e.textContent.trim())
      clipped.push({el: path(e), text: e.textContent.trim().slice(0, 50)});
  }
  for (const fo of document.querySelectorAll('foreignObject')) {
    const inner = fo.firstElementChild;
    if (!inner) continue;
    const a = fo.getBoundingClientRect(), b = inner.getBoundingClientRect();
    if (b.width > a.width + 2 || b.height > a.height + 2)
      clipped.push({el: 'diagram label', text: inner.textContent.trim().slice(0, 50),
                    box: [Math.round(a.width), Math.round(a.height)],
                    content: [Math.round(b.width), Math.round(b.height)]});
  }
  let minFont = 99, smallText = [];
  for (const e of all) {
    if (![...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) continue;
    if (e.closest('svg')) continue;
    const f = parseFloat(getComputedStyle(e).fontSize);
    if (f < minFont) minFont = f;
    if (f < 12) smallText.push({el: path(e), px: f, text: e.textContent.trim().slice(0, 40)});
  }
  const taps = [];
  for (const e of document.querySelectorAll('a, button, input, select, summary')) {
    if (!visible(e)) continue;
    const r = e.getBoundingClientRect();
    if (r.height < 24 && r.width < 24) taps.push({el: path(e), w: Math.round(r.width), h: Math.round(r.height)});
  }
  const tables = [];
  for (const t of document.querySelectorAll('table')) {
    const p = t.parentElement;
    if (!p.classList.contains('table-wrap') && t.scrollWidth > p.clientWidth + 2)
      tables.push({el: path(t), width: t.scrollWidth, column: p.clientWidth});
  }
  return {
    viewport: vw,
    page_width: document.documentElement.scrollWidth,
    page_too_wide: document.documentElement.scrollWidth > vw + 1,
    height: document.documentElement.scrollHeight,
    overflow: overflow.slice(0, 25), overflow_count: overflow.length,
    clipped: clipped.slice(0, 25), clipped_count: clipped.length,
    min_font_px: minFont, small_text: smallText.slice(0, 10), small_text_count: smallText.length,
    small_taps: taps.slice(0, 15), small_tap_count: taps.length,
    unwrapped_wide_tables: tables,
  };
}
"""


def axe_js() -> Path | None:
    js = AXE_DIR / "node_modules" / "axe-core" / "axe.min.js"
    if js.is_file():
        return js
    try:
        AXE_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "install", "--prefix", str(AXE_DIR), "--no-save",
                        "--silent", "axe-core"], check=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    return js if js.is_file() else None


def serve() -> tuple[http.server.ThreadingHTTPServer, int]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D401 - silence the access log
            pass

    handler = functools.partial(Quiet, directory=str(SITE))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def pages() -> list[str]:
    names = ["index.html", "method.html", "findings.html"]
    names += sorted(p.name for p in SITE.glob("challenge-*.html"))
    if (SITE / "running.html").is_file():
        names.append("running.html")
    return names


def contact_sheet(shots: dict, page: str, out: Path) -> None:
    from PIL import Image
    for device in DEVICES:
        pair = [shots.get((page, theme, device)) for theme in THEMES]
        if not all(pair):
            continue
        imgs = [Image.open(p) for p in pair]
        scale = min(1.0, 700 / imgs[0].width)
        imgs = [i.resize((int(i.width * scale), int(i.height * scale))) for i in imgs]
        h = min(max(i.height for i in imgs), 4000)
        sheet = Image.new("RGB", (sum(i.width for i in imgs) + 20, h), "white")
        x = 0
        for i in imgs:
            sheet.paste(i.crop((0, 0, i.width, min(i.height, h))), (x, 0))
            x += i.width + 20
        sheet.save(out / f"sheet_{page.removesuffix('.html')}_{device}.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 on a hard failure")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    out = args.out or OUT / datetime.now().strftime("%Y-%m-%d_%H%M")
    (out / "shots").mkdir(parents=True, exist_ok=True)
    axe = axe_js()
    srv, port = serve()
    report = {"at": datetime.now().isoformat(timespec="seconds"),
              "axe": str(axe) if axe else "skipped: npm unavailable", "pages": {}}
    shots: dict = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for page in pages():
            report["pages"][page] = {"bytes": (SITE / page).stat().st_size, "runs": {}}
            for theme in THEMES:
                for device, (w, h) in DEVICES.items():
                    ctx = browser.new_context(viewport={"width": w, "height": h},
                                              color_scheme=theme)
                    pg = ctx.new_page()
                    pg.goto(f"http://127.0.0.1:{port}/{page}", wait_until="load")
                    run = pg.evaluate(CHECKS_JS)
                    if axe and theme == "light" and device == "desktop":
                        pg.add_script_tag(path=str(axe))
                        res = pg.evaluate("() => axe.run(document, {runOnly: "
                                          "{type: 'tag', values: ['wcag2a', 'wcag2aa']}})")
                        run["axe"] = [{"id": v["id"], "impact": v["impact"],
                                       "nodes": len(v["nodes"]), "help": v["help"],
                                       "examples": [{"target": n["target"],
                                                     "why": n["failureSummary"][:240]}
                                                    for n in v["nodes"][:6]]}
                                      for v in res["violations"]]
                    stem = f"{page.removesuffix('.html')}_{theme}_{device}"
                    shot = out / "shots" / f"{stem}.png"
                    if run["height"] <= MAX_SHOT:
                        pg.screenshot(path=str(shot), full_page=True, timeout=120_000)
                    else:
                        # A full-page capture of a 150,000 px page times out;
                        # a viewport as tall as the cap gives the same top part.
                        pg.set_viewport_size({"width": w, "height": MAX_SHOT})
                        pg.screenshot(path=str(shot), timeout=120_000)
                        pg.set_viewport_size({"width": w, "height": h})
                    shots[(page, theme, device)] = shot
                    if device == "desktop":
                        for i, sel in enumerate(COMPONENTS.get(page, [])):
                            loc = pg.locator(sel).first
                            if loc.count():
                                loc.screenshot(path=str(out / "shots" / f"{stem}_c{i}.png"))
                    report["pages"][page]["runs"][f"{theme}/{device}"] = run
                    ctx.close()
            contact_sheet(shots, page, out)
        browser.close()
    srv.shutdown()

    hard, known = [], []

    def flag(page: str, kind: str, text: str) -> None:
        (known if (page, kind) in KNOWN else hard).append(text)

    for page, r in report["pages"].items():
        for key, run in r["runs"].items():
            if run["page_too_wide"]:
                flag(page, "page too wide",
                     f"{page} {key}: page {run['page_width']} px wide in a {run['viewport']} px viewport")
            if run["clipped_count"]:
                flag(page, "clipped", f"{page} {key}: {run['clipped_count']} clipped elements")
            for v in run.get("axe", []):
                if v["impact"] in ("serious", "critical"):
                    flag(page, f"axe {v['id']}",
                         f"{page}: axe {v['id']} ({v['impact']}, {v['nodes']} nodes)")
    report["hard_failures"] = hard
    report["known"] = {f"{p} {k}": why for (p, k), why in KNOWN.items()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"{len(report['pages'])} pages, {len(shots)} screenshots -> {out.relative_to(ROOT)}")
    for line in hard:
        print("  !!", line)
    if known:
        print(f"  {len(known)} known and accepted (see KNOWN in this script)")
    return 1 if (args.check and hard) else 0


if __name__ == "__main__":
    raise SystemExit(main())
