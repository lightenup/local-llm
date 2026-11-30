#!/usr/bin/env python3
"""How much memory does day-to-day work leave for Metal, measured?

The kernel's Metal limit, `iogpu.wired_limit_mb`, defaults to `0` (about 84%
of RAM, ~107.5 GiB on 128 GiB). §27 and §H put ~97% in thrashing territory;
the band between is unmeasured. This watcher samples the host every 30 s, tags
each sample with the limit in effect, and summarises per limit, so a raise can
be judged against a baseline instead of against "it felt fine".

Staging: run a baseline of 2-3 workdays at the current limit, then the owner
raises it one step (`sudo sysctl iogpu.wired_limit_mb=<mb>`; it resets on
reboot) and the watcher keeps going. Nothing here changes the limit.

Per sample (one JSON line):
  - wired limit, vm_stat page counts and cumulative counters (swapins,
    swapouts, pageouts, compressions), swap used, kern.memorystatus_level
  - oMLX /api/status: model_memory_used and model_memory_max. The max is
    oMLX's own ceiling. It is not the Metal limit: the memory guard sets it to
    about used + available - 10 GiB and only caps it at the Metal limit
    (FINDINGS §58), so it moves after a raise only when the host is idle.
  - the top processes by RSS

`summary` reports, per limit: p50/p95/max swap used, swap-in/out and pageout
rates, compressor size, the kernel's memory level, oMLX memory, refusals from
~/.omlx/logs/server.log*, and `fit_limit`. That is the largest Metal limit
that would still have left --margin GiB reclaimable had oMLX grown to it:
available + oMLX used - margin, where available = free + inactive +
speculative + purgeable. It is an estimate (assumed: oMLX growth comes out of
reclaimable pages first); swap and refusal rates are the measured check.
`ceiling_gap` is oMLX's ceiling minus (oMLX used + available).

`--lineup` keeps only samples whose oMLX loaded set is exactly the given
models, which drops benchmark windows; `--workhours` splits each limit into
weekday 08-18 and the rest.

    python3 bench/memory_watch.py sample --out ~/Library/Logs/llm_queue/memory_watch.jsonl
    python3 bench/memory_watch.py summary --in ~/Library/Logs/llm_queue/memory_watch.jsonl
    python3 bench/memory_watch.py summary --in ... --json results/memory_watch_summary.json
    python3 bench/memory_watch.py summary --in ... --lineup A,B,C --workhours
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

GIB = 1024 ** 3
OMLX_SETTINGS = Path.home() / ".omlx" / "settings.json"
OMLX_LOGS = Path.home() / ".omlx" / "logs"
DEFAULT_OUT = Path(os.environ.get("LLM_LOG_DIR")
                   or Path.home() / "Library" / "Logs" / "llm_queue") / "memory_watch.jsonl"
# The refusal wordings FINDINGS §27 and §31 quote, plus Metal's own OOM.
REFUSAL = re.compile(r"would exceed the metal_cap|Prefill would require|"
                     r"prefill safety cap|OutOfMemory|Insufficient Memory")
LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
VM_KEYS = {
    "Pages free": "free", "Pages active": "active", "Pages inactive": "inactive",
    "Pages speculative": "speculative", "Pages wired down": "wired",
    "Pages purgeable": "purgeable", "File-backed pages": "file_backed",
    "Anonymous pages": "anonymous", "Pages occupied by compressor": "compressor",
    "Pageouts": "pageouts", "Swapins": "swapins", "Swapouts": "swapouts",
    "Compressions": "compressions", "Decompressions": "decompressions",
}
COUNTERS = ("pageouts", "swapins", "swapouts", "compressions")


def _out(argv: list[str]) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True,
                              timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def parse_vm_stat(text: str) -> dict:
    """Page size and the VM_KEYS fields of `vm_stat`, as integers."""
    out: dict = {}
    m = re.search(r"page size of (\d+) bytes", text)
    out["page_size"] = int(m.group(1)) if m else 16384
    for line in text.splitlines():
        k, sep, v = line.partition(":")
        k = k.strip().strip('"')
        if sep and k in VM_KEYS:
            out[VM_KEYS[k]] = int(v.strip().rstrip("."))
    return out


def parse_swap(text: str) -> float | None:
    """GiB used from `sysctl vm.swapusage`."""
    m = re.search(r"used = ([\d.]+)([MG])", text)
    if not m:
        return None
    return float(m.group(1)) / (1024 if m.group(2) == "M" else 1)


def parse_ps(text: str, n: int = 10) -> list[dict]:
    """Top n of `ps -axm -o rss=,comm=`, RSS in GiB, command basename."""
    top = []
    for line in text.splitlines():
        rss, _, comm = line.strip().partition(" ")
        if rss.isdigit():
            top.append({"name": Path(comm.strip()).name[:60],
                        "rss_gib": round(int(rss) * 1024 / GIB, 2)})
        if len(top) == n:
            break
    return top


def sysctl_int(name: str) -> int | None:
    v = _out(["/usr/sbin/sysctl", "-n", name]).strip()
    return int(v) if v.lstrip("-").isdigit() else None


def omlx_status() -> dict | None:
    try:
        s = json.loads(OMLX_SETTINGS.read_text())
        port = (s.get("server") or {}).get("port", 8000)
        key = os.environ.get("OMLX_API_KEY") or (s.get("auth") or {}).get("api_key", "")
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/status",
                                     headers={"Authorization": f"Bearer {key}"})
        st = json.loads(urllib.request.urlopen(req, timeout=3).read())
    except (OSError, ValueError):
        return None
    return {"used_gib": round((st.get("model_memory_used") or 0) / GIB, 2),
            "max_gib": round((st.get("model_memory_max") or 0) / GIB, 2),
            "active": int(st.get("active_requests") or 0),
            "loaded": st.get("loaded_models") or []}


def take_sample() -> dict:
    vm = parse_vm_stat(_out(["/usr/bin/vm_stat"]))
    return {
        "ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "boot": _out(["/usr/sbin/sysctl", "-n", "kern.boottime"]).split("}")[0] + "}",
        "wired_limit_mb": sysctl_int("iogpu.wired_limit_mb"),
        "memsize_gib": round((sysctl_int("hw.memsize") or 0) / GIB, 1),
        "memorystatus_level": sysctl_int("kern.memorystatus_level"),
        "swap_used_gib": parse_swap(_out(["/usr/sbin/sysctl", "vm.swapusage"])),
        "vm": vm,
        "omlx": omlx_status(),
        "top": parse_ps(_out(["/bin/ps", "-axm", "-o", "rss=,comm="])),
    }


def gib(vm: dict, *keys: str) -> float:
    return sum(vm.get(k, 0) for k in keys) * vm.get("page_size", 16384) / GIB


def available_gib(s: dict) -> float:
    return gib(s["vm"], "free", "inactive", "speculative", "purgeable")


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 2)


def rates(samples: list[dict]) -> dict[str, list[float]]:
    """Per-minute deltas of COUNTERS between consecutive samples of one boot.

    Gaps over 5 minutes (sleep, agent stopped) and counter resets are skipped.
    """
    out: dict[str, list[float]] = {k: [] for k in COUNTERS}
    for a, b in zip(samples, samples[1:]):
        if a.get("boot") != b.get("boot"):
            continue
        secs = (dt.datetime.fromisoformat(b["ts"]) - dt.datetime.fromisoformat(a["ts"])).total_seconds()
        if not 0 < secs <= 300:
            continue
        for k in COUNTERS:
            d = b["vm"].get(k, 0) - a["vm"].get(k, 0)
            if d >= 0:
                out[k].append(d * 60 / secs)
    return out


def refusals(since: dt.datetime, until: dt.datetime, logs: Path = OMLX_LOGS) -> list[str]:
    """Timestamps of memory refusals in oMLX's server logs inside [since, until]."""
    hits = []
    for f in sorted(logs.glob("server.log*")):
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if not REFUSAL.search(line):
                continue
            m = LOG_TS.match(line)
            if m:
                t = dt.datetime.fromisoformat(m.group(1))
                if since <= t <= until:
                    hits.append(m.group(1))
    return hits


def is_workhours(s: dict) -> bool:
    t = dt.datetime.fromisoformat(s["ts"])
    return t.weekday() < 5 and 8 <= t.hour < 18


def summarise(samples: list[dict], margin: float, logs: Path = OMLX_LOGS,
              lineup: set[str] | None = None, workhours: bool = False) -> dict:
    if lineup is not None:
        samples = [s for s in samples
                   if s.get("omlx") and set(s["omlx"]["loaded"]) == lineup]
    phases: dict[str, list[dict]] = {}
    for s in samples:
        key = str(s.get("wired_limit_mb"))
        if workhours:
            key += "/work" if is_workhours(s) else "/off"
        phases.setdefault(key, []).append(s)
    out = {"margin_gib": margin, "lineup": sorted(lineup) if lineup else None,
           "phases": {}}
    for limit, ss in phases.items():
        r = rates(ss)
        used = [s["omlx"]["used_gib"] for s in ss if s.get("omlx")]
        ceil = [s["omlx"]["max_gib"] for s in ss if s.get("omlx")]
        fit = [available_gib(s) + (s["omlx"]["used_gib"] if s.get("omlx") else 0) - margin
               for s in ss]
        gap = [s["omlx"]["max_gib"] - s["omlx"]["used_gib"] - available_gib(s)
               for s in ss if s.get("omlx")]
        tops: dict[str, float] = {}
        for s in ss:
            for p in s.get("top", []):
                tops[p["name"]] = max(tops.get(p["name"], 0), p["rss_gib"])
        first = dt.datetime.fromisoformat(ss[0]["ts"]).replace(tzinfo=None)
        last = dt.datetime.fromisoformat(ss[-1]["ts"]).replace(tzinfo=None)
        ref = refusals(first, last, logs)
        out["phases"][limit] = {
            "samples": len(ss), "from": ss[0]["ts"], "to": ss[-1]["ts"],
            "omlx_max_gib": {"min": pct(ceil, 0), "p5": pct(ceil, 5), "p50": pct(ceil, 50),
                             "p95": pct(ceil, 95), "max": pct(ceil, 100)},
            "omlx_used_gib": {"p50": pct(used, 50), "p95": pct(used, 95), "max": pct(used, 100)},
            "available_gib": {"min": pct([available_gib(s) for s in ss], 0),
                              "p1": pct([available_gib(s) for s in ss], 1),
                              "p5": pct([available_gib(s) for s in ss], 5),
                              "p50": pct([available_gib(s) for s in ss], 50)},
            "fit_limit_gib": {"min": pct(fit, 0), "p1": pct(fit, 1), "p5": pct(fit, 5)},
            "ceiling_gap_gib": {"p5": pct(gap, 5), "p50": pct(gap, 50), "p95": pct(gap, 95)},
            "wired_gib": {"p50": pct([gib(s["vm"], "wired") for s in ss], 50),
                          "max": pct([gib(s["vm"], "wired") for s in ss], 100)},
            "swap_used_gib": {"p50": pct([s["swap_used_gib"] or 0 for s in ss], 50),
                              "max": pct([s["swap_used_gib"] or 0 for s in ss], 100)},
            "compressor_gib": {"p50": pct([gib(s["vm"], "compressor") for s in ss], 50),
                               "max": pct([gib(s["vm"], "compressor") for s in ss], 100)},
            "memorystatus_level": {"min": pct([s["memorystatus_level"] or 0 for s in ss], 0),
                                   "p50": pct([s["memorystatus_level"] or 0 for s in ss], 50)},
            "per_min": {k: {"p95": pct(v, 95), "max": pct(v, 100)} for k, v in r.items()},
            "refusals": len(ref), "refusal_times": ref[-10:],
            "top_peak_rss_gib": dict(sorted(tops.items(), key=lambda kv: -kv[1])[:10]),
        }
    return out


def render(summary: dict) -> str:
    lines = [f"margin {summary['margin_gib']} GiB"]
    if summary.get("lineup"):
        lines.append("lineup only: " + ", ".join(summary["lineup"]))
    for key, p in summary["phases"].items():
        limit, _, part = key.partition("/")
        label = ("default (0)" if limit == "0" else f"{limit} MB") + (f", {part}" if part else "")
        lines += [
            f"\n== iogpu.wired_limit_mb {label}: {p['samples']} samples, {p['from']} .. {p['to']}",
            f"oMLX ceiling min/p50/max {p['omlx_max_gib']['min']}/{p['omlx_max_gib']['p50']}/"
            f"{p['omlx_max_gib']['max']} GiB; used p50/p95/max "
            f"{p['omlx_used_gib']['p50']}/{p['omlx_used_gib']['p95']}/{p['omlx_used_gib']['max']}",
            f"available min/p1/p5/p50 {p['available_gib']['min']}/{p['available_gib']['p1']}/"
            f"{p['available_gib']['p5']}/{p['available_gib']['p50']} GiB",
            f"fit limit min/p1/p5 {p['fit_limit_gib']['min']}/{p['fit_limit_gib']['p1']}/{p['fit_limit_gib']['p5']} GiB",
            f"ceiling - (used + available) p5/p50/p95 {p['ceiling_gap_gib']['p5']}/"
            f"{p['ceiling_gap_gib']['p50']}/{p['ceiling_gap_gib']['p95']} GiB",
            f"wired p50/max {p['wired_gib']['p50']}/{p['wired_gib']['max']} GiB",
            f"swap used p50/max {p['swap_used_gib']['p50']}/{p['swap_used_gib']['max']} GiB; "
            f"compressor p50/max {p['compressor_gib']['p50']}/{p['compressor_gib']['max']} GiB; "
            f"memorystatus_level min/p50 {p['memorystatus_level']['min']}/{p['memorystatus_level']['p50']}",
            "per minute p95/max: " + ", ".join(
                f"{k} {v['p95']}/{v['max']}" for k, v in p["per_min"].items()),
            f"oMLX memory refusals: {p['refusals']}",
            "peak RSS: " + ", ".join(f"{k} {v}" for k, v in list(p["top_peak_rss_gib"].items())[:6]),
        ]
    return "\n".join(lines)


def load(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample", help="append one sample")
    a.add_argument("--out", type=Path, default=DEFAULT_OUT)
    b = sub.add_parser("summary", help="summarise per wired limit")
    b.add_argument("--in", dest="inp", type=Path, default=DEFAULT_OUT)
    b.add_argument("--margin", type=float, default=8.0,
                   help="GiB to keep reclaimable for macOS (default 8)")
    b.add_argument("--json", type=Path, help="also write the summary here")
    b.add_argument("--lineup", help="comma-separated oMLX models; keep only samples "
                   "with exactly this set loaded")
    b.add_argument("--workhours", action="store_true",
                   help="split each limit into weekday 08-18 and the rest")
    args = ap.parse_args(argv)

    if args.cmd == "sample":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as f:
            f.write(json.dumps(take_sample()) + "\n")
        return 0
    samples = load(args.inp)
    if not samples:
        print(f"no samples in {args.inp}", file=sys.stderr)
        return 1
    lineup = set(args.lineup.split(",")) if args.lineup else None
    summary = summarise(samples, args.margin, lineup=lineup, workhours=args.workhours)
    print(render(summary))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
