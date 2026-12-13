#!/usr/bin/env python3
"""Does the `long` role admit a prompt near its window? (FINDINGS §75)

LiteLLM's pre-call check counts with the OpenAI tokenizer, which made long
test v6's 262k prompt (260,066 Qwen tokens) 262,489, over `long`'s 262,144.
This sends that prompt once through `long` and reports LiteLLM's count and
whether it was admitted. One cold prefill, about 11 minutes, through llm_queue.

    LITELLM_KEY=<a key with access to long> python3 bench/long_limit_probe.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import longctx_hard as L  # noqa: E402

lq = L.lq
BASE = os.environ.get("LITELLM_BASE", "http://127.0.0.1:4000")


def post(path: str, body: dict, timeout: int) -> dict:
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['LITELLM_KEY']}"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main() -> int:
    calib = json.loads((ROOT / "results/longhard_v6m_8bit_a.json").read_text())["calibration"]
    _, questions, sentences = L.haystack_set(0)
    target = 262144
    reserve = L.MAX_TOKENS + lq.SAFETY_TOKENS + target // 200
    msgs = lq.make_prefix(L.build_haystack(lq.chars_for(calib, target - reserve), sentences))
    msgs += [{"role": "user", "content": questions[0]["prompt"]}]
    count = post("/utils/token_counter", {"model": "long", "messages": msgs}, 60)["total_tokens"]
    print(f"LiteLLM's count: {count} (long admits 262144)")
    t0 = time.time()
    try:
        r = post("/v1/chat/completions", {"model": "long", "messages": msgs, "max_tokens": 32}, 2400)
        print(f"ADMITTED in {time.time() - t0:.0f}s: prompt_tokens "
              f"{r['usage']['prompt_tokens']}, {r['choices'][0]['message']['content'][:60]!r}")
    except urllib.error.HTTPError as e:
        print(f"REFUSED {e.code} in {time.time() - t0:.0f}s: {e.read()[:300]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
