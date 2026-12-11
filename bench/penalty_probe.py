#!/usr/bin/env python3
"""Does presence_penalty reach the engine, and what does it cost? (backlog D11)

The Qwen3.8 cards ask for presence_penalty 1.5 in non-thinking mode. oMLX's
own MTP path drops speculative decoding for any request with a logits
processor (profiles/definitions.py, MTP exclusivity), and the 8-bit now runs
on Splash, where the effect is unmeasured. An ignored penalty would be
configured and inert (§24), so this checks the behaviour first:

- honoured: a prompt that invites repetition, greedy, with the penalty at 0
  and at 1.5; different text means the penalty arrived;
- cost: a code prompt to 300 tokens, greedy, penalty 0 and 1.5 interleaved,
  decode rate per call.

Bare models, temperature 0, thinking off, straight to oMLX (not the queue).

    python3 bench/penalty_probe.py --model Qwen3.8-27B-8bit --model Qwen3.8-27B-oQ4e-mtp
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omlx_client import Omlx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPEAT = [{"role": "user", "content":
           "Write the word banana 120 times, separated by single spaces. "
           "Nothing else."}]
CODE = [{"role": "user", "content":
         "Write a Python function that merges two sorted lists, with a docstring "
         "and three doctests."}]
OFF = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.0}


def ask(o, model, msgs, pp, max_tokens):
    return o.timed_chat(msgs, model=model, max_tokens=max_tokens,
                        presence_penalty=pp, **OFF)


def probe(o: Omlx, model: str, reps: int) -> dict:
    print(f"== {model}")
    ask(o, model, CODE, 0.0, 32)                      # load and warm
    rep = {pp: ask(o, model, REPEAT, pp, 400) for pp in (0.0, 1.5)}
    honoured = rep[0.0]["text"] != rep[1.5]["text"]
    for pp, r in rep.items():
        print(f"   repeat pp={pp}: {r['completion_tokens']} tokens, "
              f"banana x{r['text'].lower().count('banana')}  {r['text'][:60]!r}")
    rates = {0.0: [], 1.5: []}
    for i in range(reps):
        for pp in ((0.0, 1.5) if i % 2 == 0 else (1.5, 0.0)):
            r = ask(o, model, CODE, pp, 300)
            rates[pp].append(r["completion_tokens"] / r["wall_s"])
    med = {pp: round(statistics.median(v), 1) for pp, v in rates.items()}
    print(f"   honoured: {honoured}   decode median tok/s: pp 0 -> {med[0.0]}, "
          f"pp 1.5 -> {med[1.5]}  ({med[1.5] / med[0.0]:.2f}x)")
    return {"model": model, "honoured": honoured,
            "repeat": {str(pp): {"tokens": r["completion_tokens"],
                                 "banana": r["text"].lower().count("banana"),
                                 "text": r["text"][:400]} for pp, r in rep.items()},
            "decode_tok_s": {str(pp): [round(x, 1) for x in v] for pp, v in rates.items()},
            "median_tok_s": {str(pp): v for pp, v in med.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "penalty_probe.json")
    args = ap.parse_args()
    o = Omlx()
    runs = [probe(o, m, args.reps) for m in args.model]
    args.out.write_text(json.dumps(
        {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": runs}, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
