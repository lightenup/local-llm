#!/bin/bash
# Backlog A15: is the oQ6's decode lead real at the context sizes opencode
# sessions reach? tp_a15_oq6_splash against tp_splash173_8bit was one run each,
# the lead was larger than the weights' 22% shrink explains, and it reversed at
# 64k. Three rounds per model at 16k, 32k and 64k, 512 tokens generated, order
# ABBA-AB, both on Splash 1.7.3 planned at 262,144 tokens; only the model under
# test is loaded among the two. The EXIT trap restores the shipped state.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
O6=Qwen3.8-27B-oQ6
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

use() {  # model-to-load model-to-unload
  python3 - "$2" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.unload(sys.argv[1])
except Exception as e:
    print("  unload:", e)
time.sleep(20)  # an unload is not synchronous (backlog A6c)
PY
  python3 -u bench/set_variant.py apply splash_262k --model "$1"
}
tp() {  # model label
  python3 -u bench/throughput.py "$2" --model "$1" --lengths 16384 32768 65536 --gen 512 \
    || note "throughput $2 FAILED"
}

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
  python3 -u bench/doctor.py --quick --out results/doctor_after_a15_tp_repeat.json
  note "end"
}
trap finish EXIT

for r in 1 2 3; do
  if [ "$r" = 2 ]; then order="$O6 $B"; else order="$B $O6"; fi
  for m in $order; do
    if [ "$m" = "$B" ]; then other=$O6; tag=8bit; else other=$B; tag=oq6; fi
    note "round $r: $tag"
    use "$m" "$other" || { note "load $tag FAILED"; continue; }
    tp "$m" "a15r_${tag}_r$r"
  done
done
