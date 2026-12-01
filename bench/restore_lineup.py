#!/usr/bin/env python3
"""Load the shipped lineup again at the end of a round, without hurting clients.

Every round's EXIT trap used to carry its own copy of this, and the copies
reloaded oMLX on any load error. A 409 "already loading" is no error: a probe
had started the load. The reload that followed unloaded gemma 4 ms after
llm_queue had granted it a request, oMLX never ended that response, and the
queue held every model behind it for 11 hours (FINDINGS §60).

Now:
  * 409 "already loading" waits for that load to land;
  * only a real failure (oMLX caches one until a reload, backlog B7) reloads;
  * the reload waits up to IDLE_WAIT seconds for llm_queue to go idle, since
    a reload drops whatever request is in flight.

    python3 bench/restore_lineup.py            # the shipped lineup
    python3 bench/restore_lineup.py A B        # these models
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omlx_client import Omlx, OmlxError  # noqa: E402

LINEUP = ("Qwen3.8-27B-8bit", "gemma-4-26B-A4B-it-oQ6e-mtp",
          "Qwen3-Embedding-0.6B-8bit", "Qwen3-Reranker-0.6B-mxfp8")
QUEUE_STATUS = "http://127.0.0.1:8001/queue/status"
IDLE_WAIT = 600.0      # the queue's own --max-wait
LOAD_WAIT = 900.0      # Omlx.load's timeout
POLL = 5.0


def queue_status() -> dict:
    with urllib.request.urlopen(QUEUE_STATUS, timeout=5) as r:
        return json.load(r)


def _loaded(o) -> set[str]:
    return {m["id"] for m in o.models() if m.get("loaded")}


def _wait(cond, timeout, sleep, clock) -> bool:
    end = clock() + timeout
    while not cond():
        if clock() >= end:
            return False
        sleep(POLL)
    return True


def _queue_idle(status) -> bool:
    try:
        s = status()
    except OSError:
        return True            # no queue in front, nothing to hurt
    return s.get("running") is None and not s.get("depth")


def _load_all(o, models, sleep, clock, log) -> list[str]:
    """Returns the models whose load really failed."""
    failed = []
    for m in models:
        try:
            o.load(m)
        except OmlxError as e:
            if " 409:" in str(e) and "already loading" in str(e):
                log(f"  {m}: already loading, waiting")
                if _wait(lambda: m in _loaded(o), LOAD_WAIT, sleep, clock):
                    continue
            log(f"  load {m}: {str(e)[:160]}")
            failed.append(m)
    return failed


def restore(o, lineup=LINEUP, *, queue_status=queue_status, sleep=time.sleep,
            clock=time.monotonic, log=print) -> list[str]:
    failed = _load_all(o, lineup, sleep, clock, log)
    if failed:
        if not _wait(lambda: _queue_idle(queue_status), IDLE_WAIT, sleep, clock):
            log(f"  llm_queue still busy after {IDLE_WAIT:.0f}s; reloading anyway")
        log("  reload:", o.post("/admin/api/reload", {}, timeout=300))
        _load_all(o, failed, sleep, clock, log)
    loaded = sorted(_loaded(o))
    log("  loaded:", loaded)
    return loaded


if __name__ == "__main__":
    restore(Omlx(), tuple(sys.argv[1:]) or LINEUP)
