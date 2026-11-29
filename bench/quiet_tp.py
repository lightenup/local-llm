#!/usr/bin/env python3
"""Run bench/throughput.py in the quiet gap after a queue probe, and record
whether anything reached the queue while it ran.

A probe burst reaches llm_queue every ~5 minutes (FINDINGS §56). During the
first A15 throughput repeat it hit the 8-bit in the middle of two oQ6 rounds
and loaded it beside the model under test. This waits for a burst to end,
unloads the models named by --unload, then runs the benchmark while it polls
the queue's metrics every second. The traffic seen is written into the result
under "quiet":

    python3 bench/quiet_tp.py LABEL --model M --unload OTHER -- --lengths 16384
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omlx_client import Omlx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
METRICS = "http://127.0.0.1:9464/metrics"
BURST_REQUESTS = 3     # a probe burst is qwen-code, qwen-reason and gemma
IDLE_AFTER_BURST = 20  # seconds of idle after the burst's last request
IDLE_FALLBACK = 90     # or this long idle, if the burst was shorter
WAIT_FOR_BURST = 420   # give up waiting for a probe after this long


def queue_state() -> tuple[int, str | None, float]:
    """(busy, running model, finished requests) from llm_queue's metrics."""
    text = urllib.request.urlopen(METRICS, timeout=3).read().decode()
    busy = int(re.search(r"^llm_queue_busy (\d+)", text, re.M).group(1))
    m = re.search(r'^llm_queue_running\{model="([^"]+)"\} 1', text, re.M)
    done = sum(float(v) for v in re.findall(r"^llm_queue_requests_total\{[^}]*\} (\S+)", text, re.M))
    return busy, m.group(1) if m else None, done


def wait_for_quiet() -> dict:
    t0, seen, idle_since = time.time(), False, None
    done0 = queue_state()[2]
    while time.time() - t0 < WAIT_FOR_BURST:
        busy, _, done = queue_state()
        if busy:
            seen, idle_since = True, None
        elif seen:
            idle_since = idle_since or time.time()
            idle = time.time() - idle_since
            if (done - done0 >= BURST_REQUESTS and idle >= IDLE_AFTER_BURST) \
                    or idle >= IDLE_FALLBACK:
                break
        time.sleep(1)
    return {"burst_seen": seen, "burst_requests": queue_state()[2] - done0,
            "waited_s": round(time.time() - t0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--model", required=True)
    ap.add_argument("--unload", nargs="*", default=[])
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    args, rest = ap.parse_args(argv[:cut]), argv[cut + 1:]

    quiet = wait_for_quiet()
    print(f"  quiet: {quiet}", flush=True)
    o = Omlx()
    for m in args.unload:
        if any(x["id"] == m and x.get("loaded") for x in o.models()):
            o.unload(m)
            print(f"  unloaded {m}", flush=True)
    time.sleep(15)  # an unload is not synchronous (backlog A6c)
    quiet["loaded_before"] = [x["id"] for x in o.models() if x.get("loaded")]
    print(f"  loaded before: {quiet['loaded_before']}", flush=True)

    busy_s, models, stop = [0], set(), threading.Event()
    done0 = queue_state()[2]

    def poll():
        while not stop.wait(1):
            try:
                busy, running, _ = queue_state()
            except Exception:
                continue
            if busy:
                busy_s[0] += 1
                models.add(running)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    rc = subprocess.call([sys.executable, "-u", str(ROOT / "bench/throughput.py"),
                          args.label, "--model", args.model, *rest])
    stop.set()
    th.join()
    quiet.update({
        "queue_busy_s": busy_s[0],
        "queue_models": sorted(m for m in models if m),
        "queue_requests_finished": queue_state()[2] - done0,
        "loaded_after": [x["id"] for x in o.models() if x.get("loaded")],
    })
    quiet["clean"] = quiet["queue_busy_s"] == 0 and quiet["queue_requests_finished"] == 0
    print(f"  traffic during run: {quiet}", flush=True)
    out = ROOT / "results" / f"tp_{args.label}.json"
    if rc == 0 and out.exists():
        data = json.loads(out.read_text())
        data["quiet"] = quiet
        out.write_text(json.dumps(data, indent=2) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
