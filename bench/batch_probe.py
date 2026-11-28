#!/usr/bin/env python3
"""Concurrent decode, measured from each stream's own token timeline.

oMLX's admin batch benchmark changed its tg_tps formula between 0.7.4.dev1 and
0.8.4: the old one counted tokens that early requests produced while later
ones were still queued or in prefill, so a batch that did not run in parallel
reported up to batch_size times its real decode. This probe does not depend on
either formula. It sends N streaming chat requests at once straight to oMLX
(not through llm_queue, which serves one at a time), records when each content
chunk arrives, and reports:

  overlap_tps   tokens produced while all N streams were decoding, divided by
                that window: the true aggregate decode at width N
  wall_tps      all completion tokens / wall time, prefill included
  serial_frac   how much of the run had at most one stream decoding

Usage:
    python3 bench/batch_probe.py --model Qwen3.8-27B-8bit --widths 1 2 4 --label x
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
import uuid

from omlx_client import API_KEY, BASE, Omlx

TOPICS = ["an LRU cache", "a JSON tokenizer", "a priority queue", "a CSV parser",
          "a rate limiter", "a trie", "an interval tree", "a URL router"]


def prompt(i: int, words: int) -> str:
    # A unique prefix per request and per run, so no prefix cache answers it.
    filler = " ".join(f"note{j}" for j in range(words))
    return (f"[{uuid.uuid4()}] Context, ignore: {filler}\n\n"
            f"Write a complete, well-commented Python module implementing "
            f"{TOPICS[i % len(TOPICS)]}, with tests. Code only.")


def stream(model: str, text: str, max_tokens: int, out: dict) -> None:
    body = json.dumps({
        "model": model, "stream": True, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
    out["start"] = time.perf_counter()
    chunks: list[tuple[float, int]] = []  # (time, characters)
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                out["usage"] = d["usage"]
            for c in d.get("choices") or []:
                txt = (c.get("delta") or {}).get("content") or ""
                if txt:
                    chunks.append((time.perf_counter(), len(txt)))
    out["end"] = time.perf_counter()
    out["chunks"] = chunks


def run(model: str, width: int, max_tokens: int, words: int) -> dict:
    outs = [{} for _ in range(width)]
    threads = [threading.Thread(target=stream, args=(model, prompt(i, words), max_tokens, outs[i]))
               for i in range(width)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Chunks carry characters; scale them to the stream's reported tokens.
    for o in outs:
        chars = sum(n for _, n in o["chunks"]) or 1
        tok = (o.get("usage") or {}).get("completion_tokens") or 0
        o["timeline"] = [(t, n * tok / chars) for t, n in o["chunks"]]
        o["first"] = o["chunks"][0][0] if o["chunks"] else o["end"]
        o["last"] = o["chunks"][-1][0] if o["chunks"] else o["end"]
        o["tokens"] = tok
    t0 = min(o["start"] for o in outs)
    lo, hi = max(o["first"] for o in outs), min(o["last"] for o in outs)
    window = hi - lo
    in_window = sum(n for o in outs for t, n in o["timeline"] if lo < t <= hi)
    # Time during which at most one stream was between its first and last chunk.
    edges = sorted({o["first"] for o in outs} | {o["last"] for o in outs})
    solo = sum(b - a for a, b in zip(edges, edges[1:])
               if sum(1 for o in outs if o["first"] <= a and o["last"] >= b) <= 1)
    span = max(o["last"] for o in outs) - min(o["first"] for o in outs)
    wall = max(o["end"] for o in outs) - t0
    return {
        "width": width,
        "tokens": [o["tokens"] for o in outs],
        "ttft_s": [round(o["first"] - t0, 3) for o in outs],
        "end_s": [round(o["end"] - t0, 3) for o in outs],
        "per_stream_tps": [round(o["tokens"] / max(o["last"] - o["first"], 1e-9), 1) for o in outs],
        "overlap_window_s": round(window, 3),
        "overlap_tps": round(in_window / window, 1) if window > 0.2 else None,
        "wall_s": round(wall, 3),
        "wall_tps": round(sum(o["tokens"] for o in outs) / wall, 1),
        "serial_frac": round(solo / span, 2) if span > 0 and width > 1 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--words", type=int, default=600, help="filler words, ~1k-token prompts")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    from engine_info import engine_snapshot
    o = Omlx()
    run(args.model, 1, 32, 50)  # warm the engine
    rows = []
    for w in args.widths:
        for rep in range(args.repeats):
            r = run(args.model, w, args.max_tokens, args.words)
            r["rep"] = rep
            rows.append(r)
            print(f"  width {w} rep {rep}: overlap {r['overlap_tps']} t/s over "
                  f"{r['overlap_window_s']} s, wall {r['wall_tps']} t/s, "
                  f"serial {r['serial_frac']}, ttft {r['ttft_s']}, tokens {r['tokens']}")
    Omlx.save(f"batchprobe_{args.label}", {
        "label": args.label, "model_id": args.model, "request": vars(args),
        "engine": engine_snapshot(o, args.model.split(":")[0]), "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
