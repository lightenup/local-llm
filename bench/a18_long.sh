#!/bin/bash
# Backlog A18 step 5: `long`. Needle retrieval and multi-hop
# (bench/longctx_quality.py), one haystack per length, prefix cache reused.
#   A  the 8-bit through qwen-long at 131k and 262k, its window, on Splash
#      1.7.6: the same-session control (the stored one is Splash 1.7.3, §53)
#   B  Qwen4-35B-A3B-oQ4e alone (everything else unloaded) through q4-long at
#      131k, 262k, 512k and 1M. Beyond 262k only the candidate can run, so
#      those lengths are pass or fail plus cold prefill time, not a pairing.
# q4-long is capped at 131,072 (profiles/qwen4.py); the cap is lifted to the
# native 1,048,576 for this run only. The EXIT trap puts it back, unloads the
# candidate and restores the shipped lineup.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
Q=Qwen4-35B-A3B-oQ4e-mtp
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
cap() {  # max_context_window for q4-long
  python3 - "$Q" "$1" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    # A profile PUT replaces its settings block, so merge onto the stored one.
    stored = next(p for p in o.list_profiles(sys.argv[1]) if p["name"] == "longctx")
    o.update_profile("longctx", sys.argv[1],
                     settings={**stored["settings"], "max_context_window": int(sys.argv[2])})
    print(f"  q4-long max_context_window={sys.argv[2]}")
except Exception as e:
    print(f"  cap {sys.argv[2]}: {str(e)[:160]}")
PY
}
unload_all() {
  python3 - <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in [x["id"] for x in o.models() if x.get("loaded")]:
    o.unload(m)
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}

finish() {
  note "restore shipped state"
  cap 131072
  unload_all
  python3 -u bench/restore_lineup.py
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set qwen4 --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a18_long.json
  note "end"
}
trap finish EXIT

python3 -u bench/restore_lineup.py
note "A: the 8-bit at 131k and 262k (Splash 1.7.6)"
python3 -u bench/longctx_quality.py --model "$B:qwen-long" --lengths 131072 262144 \
  --label longctx_a18_8bit_splash176 || note "longctx 8-bit FAILED"

note "B: Qwen4 oQ4e alone at 131k to 1M"
unload_all
cap 1048576
python3 -u bench/longctx_quality.py --model "$Q:q4-long" \
  --lengths 131072 262144 524288 1048576 --max-length-seconds 7200 \
  --label longctx_a18_oq4e || note "longctx oQ4e FAILED"
