#!/bin/bash
# Backlog A15, pass 2 of the throughput repeat. Pass 1 (a15_tp_repeat.sh) ran
# while a queue probe burst every ~5 minutes reached the 8-bit and loaded it in
# the middle of two oQ6 rounds. Same design, order reversed (oQ6 first), each
# run started by bench/quiet_tp.py in the gap after a burst, with the other
# model unloaded right before and the queue polled during the run.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
O6=Qwen3.8-27B-oQ6
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

finish() {
  note "restore shipped state"
  python3 - "$O6" "$B" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.update_settings({"external_engine": None, "dflash_draft_model": None,
                   "max_context_window": None}, sys.argv[1])
try:
    o.unload(sys.argv[1])
except Exception as e:
    print("  unload oQ6:", e)
o.load(sys.argv[2])
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a15_tp_pass2.json
  note "end"
}
trap finish EXIT

for r in 1 2 3; do
  if [ "$r" = 2 ]; then order="$B $O6"; else order="$O6 $B"; fi
  for m in $order; do
    if [ "$m" = "$B" ]; then other=$O6; tag=8bit; else other=$B; tag=oq6; fi
    note "round $r: $tag"
    python3 -u bench/set_variant.py apply splash_262k --model "$m" || { note "load $tag FAILED"; continue; }
    python3 -u bench/quiet_tp.py "a15r2_${tag}_r$r" --model "$m" --unload "$other" -- \
      --lengths 16384 32768 65536 --gen 512 || note "throughput $tag r$r FAILED"
  done
done
