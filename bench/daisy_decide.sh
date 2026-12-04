#!/bin/bash
# DaisyRose-27B oQ8e against the 8-bit under docs/METHOD.md "Deciding": both
# arms in one session, so no stored arm decides anything (FINDINGS §59 had the
# 8-bit's code arm from 2026-11-27). Same suites and sizes as the stored runs,
# so the 8-bit's new arms also measure how far a stored arm drifts.
#
# Order A B | B A, one swap each way, so slow drift falls on both arms:
#   S1  the 8-bit: code (humaneval, mbpp, livecodebench at 500)
#   S2  the oQ8e on Splash: code, then reason (mmlu_pro, gsm8k at 500, thinking
#       off), then taskbench agent and code through llm_queue
#   S3  the 8-bit: reason, then taskbench agent and code through llm_queue
#
# The 8-bit is down during S2. The EXIT trap restores the shipped state through
# bench/restore_lineup.py and runs doctor, however the run ends.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
D=DaisyRose-27B-oQ8e-mtp
QUEUE_BASE="http://127.0.0.1:8001"
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
acc() {  # label group model [extra args]
  local label=$1 group=$2 model=$3; shift 3
  python3 -u bench/accuracy.py "$group" --label "$label" --model "$model" \
    --samples 500 --batch 8 "$@" || note "accuracy $label FAILED"
}
PROXY_KEY=$(python3 -c "import sys; sys.path.insert(0, 'bench'); from omlx_client import API_KEY; print(API_KEY)")
task() {  # model label
  PROXY_BASE="$QUEUE_BASE" PROXY_KEY="$PROXY_KEY" python3 -u bench/taskbench.py run \
    --model "$1" --label "$2" --repeats 5 || note "taskbench $2 FAILED"
}
reset_daisy() {
  python3 - "$D" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.update_settings({"external_engine": None, "dflash_draft_model": None,
                       "mtp_enabled": False, "max_context_window": None}, sys.argv[1])
    o.unload(sys.argv[1])
except Exception as e:
    print(f"  reset {sys.argv[1]}: {str(e)[:160]}")
PY
}
unload() {
  python3 - "$1" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.unload(sys.argv[1])
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}

finish() {
  note "restore shipped state"
  reset_daisy
  python3 -u bench/restore_lineup.py
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_daisy_decide.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start daisy-decide \
  --step "decide_8bit_code|$B|humaneval,mbpp,livecodebench|500" \
  --step "decide_oq8e_code|$D|humaneval,mbpp,livecodebench|500" \
  --step "decide_oq8e_reason|$D|mmlu_pro,gsm8k|500" \
  --step "decide_8bit_reason|$B|mmlu_pro,gsm8k|500"

note "S1: the 8-bit, code"
acc decide_8bit_code code "$B"

note "S2: the oQ8e on Splash"
unload "$B"
python3 -u bench/set_variant.py apply splash --model "$D" || { note "S2 Splash FAILED"; exit 1; }
python3 -u profiles/apply.py --model "$D" || note "S2 profiles FAILED"
acc decide_oq8e_code code "$D"
acc decide_oq8e_reason reason "$D" --suites mmlu_pro gsm8k
task "$D:qwen-agent" decide_oq8e_agent
task "$D:qwen-code" decide_oq8e_code

note "S3: the 8-bit, reason and taskbench"
reset_daisy
python3 -u bench/restore_lineup.py
python3 -u bench/set_variant.py apply splash_262k || { note "S3 8-bit FAILED"; exit 1; }
acc decide_8bit_reason reason "$B" --suites mmlu_pro gsm8k
task "$B:qwen-agent" decide_8bit_agent
task "$B:qwen-code" decide_8bit_code
