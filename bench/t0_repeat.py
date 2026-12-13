#!/usr/bin/env python3
"""Why temperature 0 does not repeat: the long test's control, twice per setup.

The long test v4 asked the 8-bit the same questions twice at temperature 0 and
85% of outcomes, 43% of answer texts, came back the same (FINDINGS §68). This
asks one haystack's control questions (bench/longctx_hard.py, haystack 0, the
sections without filler, about 6k tokens) twice in each of four setups and
counts identical answer texts and outcomes between the two passes:

  served     Splash with the DFlash draft, as the 8-bit is served
  no-draft   Splash without the draft
  omlx       oMLX's own engine, no draft
  no-cache   as served, each request opening with a unique line, so no
             request reuses another's cached prefix

The model's engine settings are restored at the end, whatever happens.

    python3 bench/t0_repeat.py --label t0_repeat_8bit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx_hard as lh  # noqa: E402
import longctx_quality as lq  # noqa: E402
from engine_info import engine_snapshot  # noqa: E402
from omlx_client import Omlx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen3.8-27B-8bit"
KEYS = ("external_engine", "dflash_draft_model", "mtp_enabled")
SETUPS = {
    "served": None,  # the stored settings
    "no-draft": {"dflash_draft_model": None},
    "omlx": {"external_engine": None, "dflash_draft_model": None},
    "no-cache": None,
}


def reload(o: Omlx, patch: dict | None, stored: dict) -> dict:
    """Apply a settings patch (None: the stored settings) and drop the loaded copy."""
    o.update_settings({**stored, **(patch or {})}, MODEL)
    try:
        o.unload(MODEL)
    except Exception:  # noqa: BLE001  not loaded is fine
        pass
    time.sleep(20)  # an unload is not synchronous (backlog A6c)
    s = o.settings(MODEL)
    return {k: s.get(k) for k in KEYS}


def one_pass(o: Omlx, questions: list[dict], sentences: list[str], fresh: bool) -> list[dict]:
    haystack = lh.build_haystack(0, sentences, filler=False)
    out = []
    for q in questions:
        head = f"Request {uuid.uuid4().hex}.\n\n" if fresh else ""
        r = lh.ask(o, MODEL, lq.make_prefix(head + haystack), q["prompt"])
        out.append({"text": r["text"].strip(), "correct": bool(r["ok"]) and
                    lh.score(q["expected"], r["text"].strip(), q["kind"]),
                    "cached_tokens": r["cached_tokens"], "wall_s": r["wall_s"],
                    "error": r["error"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--setups", nargs="+", default=list(SETUPS))
    args = ap.parse_args()
    o = Omlx()
    stored = {k: o.settings(MODEL).get(k) for k in KEYS}
    _, questions, sentences = lh.haystack_set(0)
    print(f"== temperature-0 repeat on {MODEL}, {len(questions)} questions, stored {stored}")
    result = {"model": MODEL, "timestamp": datetime.now(timezone.utc).isoformat(),
              "stored_settings": stored, "question_set": lh.QUESTION_SET,
              "questions": len(questions), "setups": {}}
    try:
        for name in args.setups:
            settings = reload(o, SETUPS[name], stored)
            passes = [one_pass(o, questions, sentences, name == "no-cache") for _ in range(2)]
            a, b = passes
            same_text = sum(x["text"] == y["text"] for x, y in zip(a, b))
            same_outcome = sum(x["correct"] == y["correct"] for x, y in zip(a, b))
            result["setups"][name] = {
                "settings": settings, "engine": engine_snapshot(o, MODEL),
                "same_text": same_text, "same_outcome": same_outcome,
                "correct": [sum(x["correct"] for x in p) for p in passes],
                "errors": sum(1 for p in passes for x in p if x["error"]),
                "mean_wall_s": round(sum(x["wall_s"] for p in passes for x in p)
                                     / (2 * len(questions)), 3),
                "passes": passes}
            print(f"   {name:9} same text {same_text}/{len(questions)}, same outcome "
                  f"{same_outcome}/{len(questions)}, correct {result['setups'][name]['correct']}, "
                  f"{settings}")
    finally:
        print(f"   restored {reload(o, None, stored)}")
    path = ROOT / f"results/{args.label}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"  saved -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
