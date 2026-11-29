#!/usr/bin/env python3
"""Fold a throughput repeat's six runs into medians per model and length.

    python3 bench/a15_tp_summary.py           # pass 1 (a15_tp_repeat.sh) -> tp_a15_repeat_summary.json
    python3 bench/a15_tp_summary.py --pass 2  # pass 2 (a15_tp_pass2.sh)  -> tp_a15_pass2_summary.json

One file the dashboard can cite: rows of {model, pp, decode_tps, prefill_tps}
as medians of three rounds, with each round's values and the Splash budget kept.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
ARMS = {"8bit": "Qwen3.8-27B-8bit", "oq6": "Qwen3.8-27B-oQ6"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="n", type=int, default=1, choices=(1, 2))
    n = ap.parse_args().n
    prefix, name = {1: ("a15r", "tp_a15_repeat_summary"),
                    2: ("a15r2", "tp_a15_pass2_summary")}[n]
    rows, budgets, clean = [], {}, {}
    for tag, model in ARMS.items():
        runs = [json.loads((RESULTS / f"tp_{prefix}_{tag}_r{r}.json").read_text())
                for r in (1, 2, 3)]
        # pass 1 did not watch the queue; None there means not checked
        clean[tag] = [run.get("quiet", {}).get("clean") for run in runs]
        budgets[tag] = runs[0]["engine"]["splash"]["memory_budget_gb"]
        for i, target in enumerate((16384, 32768, 65536)):
            cells = [run["summary"][i] for run in runs]
            rows.append({
                "key": f"{tag}_{target}",
                "model": model,
                "pp": target,
                "decode_tps": statistics.median(c["decode_tps"] for c in cells),
                "prefill_tps": statistics.median(c["prefill_tps"] for c in cells),
                "decode_tps_runs": [c["decode_tps"] for c in cells],
                "prefill_tps_runs": [c["prefill_tps"] for c in cells],
            })
    out = {"label": name, "rounds": 3,
           "order": "ABBA-AB" if n == 1 else "BAAB-BA",
           "source": [f"tp_{prefix}_{t}_r{r}.json" for t in ARMS for r in (1, 2, 3)],
           "clean": clean, "memory_budget_gb": budgets, "summary": rows}
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("clean runs:", clean)
    for r in rows:
        print(f"{r['model']:20} {r['pp']:6}  decode {r['decode_tps']:6.1f} {r['decode_tps_runs']}"
              f"  prefill {r['prefill_tps']:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
