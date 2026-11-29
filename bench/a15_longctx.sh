#!/bin/bash
# Backlog A15, the check the round left out: needle retrieval at 131k and 262k
# for the oQ6 on Splash sized for 256K, against longctx_splash_8bit and
# longctx_splash173_8bit_262k (FINDINGS §45). The 8-bit is unloaded for the
# run; the EXIT trap restores the shipped state and runs doctor.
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
  python3 -u bench/doctor.py --quick --out results/doctor_after_a15_longctx.json
  note "end"
}
trap finish EXIT

note "the oQ6 on Splash at 262k, the 8-bit unloaded"
python3 - "$B" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.unload(sys.argv[1])
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
python3 -u bench/set_variant.py apply splash_262k --model "$O6" || exit 1
python3 -u bench/longctx_quality.py --model "$O6:qwen-long" --lengths 131072 262144 \
  --label longctx_a15_oq6_262k || note "longctx FAILED"
