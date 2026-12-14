#!/usr/bin/env python3
"""What serving Qwen4 on demand costs the shipped lineup (backlog A19).

From the shipped lineup: a cold 262k `long` answer on Qwen4, then the first
answer of each lineup model it may have evicted (`fast` gemma, embed,
`coder` the 8-bit), timing each and recording what is loaded after it.

The `long` prompt starts with a run id, so no prefix cache (memory or SSD)
can serve it: the first measurement on 2026-12-14 reused the retrieval
check's cached prefix and read 13 s for a load and prefill that takes
over a minute. Run with the homelab gateway stopped; restores nothing
itself (`bench/restore_lineup.py` after).

    python3 bench/a19_swap.py [--out results/a19_swap.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import longctx_hard as L  # noqa: E402
from omlx_client import Omlx  # noqa: E402

Q = "Qwen4-35B-A3B-oQ4e-mtp"
FAST = "gemma-4-26B-A4B-it-oQ6e-mtp:g4m-agent"
EMBED = "Qwen3-Embedding-0.6B-8bit"
CODER = "Qwen3.8-27B-8bit:qwen-code"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/a19_swap.json")
    args = ap.parse_args()
    o = Omlx()

    def loaded() -> list[str]:
        return [m["id"] for m in o.models() if m.get("loaded")]

    calib = json.loads((ROOT / "results/longhard_v6m_q4_a.json").read_text())["calibration"]
    _, qs, sent = L.haystack_set(0)
    target = 262144
    hay = L.build_haystack(L.lq.chars_for(calib, target - (L.MAX_TOKENS + L.lq.SAFETY_TOKENS
                                                           + target // 200)), sent)
    msgs = L.lq.make_prefix(hay) + [{"role": "user", "content": qs[0]["prompt"]}]
    run_id = time.strftime("%Y%m%dT%H%M%S")
    msgs[0] = {**msgs[0], "content": f"Run {run_id}.\n\n" + msgs[0]["content"]}

    out: dict = {"run_id": run_id, "before": loaded()}
    print(f"  before: {out['before']}")

    def timed(name: str, fn) -> None:
        t = time.perf_counter()
        try:
            r = fn()
            out[name] = round(time.perf_counter() - t, 1)
            usage = (r or {}).get("usage") if isinstance(r, dict) else None
            if usage:
                out[name + "_usage"] = usage
        except Exception as e:  # recorded, not raised: the next step still runs
            out[name] = f"{type(e).__name__}: {str(e)[:160]}"
        out[name + "_loaded_after"] = loaded()
        print(f"  {name}: {out[name]}  loaded {out[name + '_loaded_after']}")

    timed("qwen4_cold_262k_s", lambda: o.chat(msgs, model=f"{Q}:q4-long", max_tokens=64,
                                              timeout=2400))
    timed("fast_first_answer_s", lambda: o.chat([{"role": "user", "content": "Say ok."}],
                                                model=FAST, max_tokens=8, timeout=600))
    timed("embed_first_answer_s", lambda: o.post("/v1/embeddings",
                                                 {"model": EMBED, "input": "ok"},
                                                 timeout=600, admin=False))
    timed("coder_first_answer_s", lambda: o.chat([{"role": "user", "content": "Say ok."}],
                                                 model=CODER, max_tokens=8, timeout=900))
    out["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (ROOT / args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"  saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
