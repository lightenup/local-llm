#!/bin/bash
# DaisyRose-27B oQ8e, the role it was first proposed for: needle retrieval at
# 131k and 262k through qwen-long on Splash sized for 256K, against
# longctx_splash173_8bit_262k (FINDINGS §53). Runs after bench/daisy_round.sh.
# First taskbench again: the round sent it to LiteLLM, which has no route for
# the oQ8e's profiles, and every call failed (http_error). This run goes to
# llm_queue directly, against the 8-bit's controls taken the same way on the
# same engine (task_a15_8bit_*_q, backlog A15).
# The 8-bit is unloaded for the run; the EXIT trap restores the shipped state
# and runs doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
D=DaisyRose-27B-oQ8e-mtp
QUEUE_BASE="http://127.0.0.1:8001"
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

finish() {
  note "restore shipped state"
  python3 - "$D" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.update_settings({"external_engine": None, "dflash_draft_model": None,
                       "mtp_enabled": False, "max_context_window": None}, sys.argv[1])
    o.unload(sys.argv[1])
except Exception as e:
    print("  reset DaisyRose:", str(e)[:160])
PY
  python3 -u bench/restore_lineup.py  # waits for an idle queue before any reload (§60)
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_daisy_long.json
  note "end"
}
trap finish EXIT

note "the oQ8e on Splash at 262k, the 8-bit unloaded"
python3 - "$B" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.unload(sys.argv[1])
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
python3 -u bench/set_variant.py apply splash_262k --model "$D" || exit 1
python3 -u profiles/apply.py --model "$D" || note "profiles FAILED"

note "taskbench through llm_queue"
PROXY_KEY=$(python3 -c "import sys; sys.path.insert(0, 'bench'); from omlx_client import API_KEY; print(API_KEY)")
for prof in agent code; do
  PROXY_BASE="$QUEUE_BASE" PROXY_KEY="$PROXY_KEY" python3 -u bench/taskbench.py run \
    --model "$D:qwen-$prof" --label "daisy_oq8e_${prof}_q" --repeats 5 \
    || note "taskbench $prof FAILED"
done

note "retrieval at 131k and 262k"
python3 -u bench/longctx_quality.py --model "$D:qwen-long" --lengths 131072 262144 \
  --label longctx_daisy_oq8e_262k || note "longctx FAILED"
