#!/bin/bash
# DaisyRose-27B oQ8e, 2026-11-30 night: does it take the 8-bit's roles? The
# build was chosen by bench/daisy_select.sh (KL 0.032 against its bf16, every
# engine check passed). oMLX 0.8.4, Splash 1.7.3, the 27B's DFlash2 drafter.
#
#   S0  wait for the start time (default 18:00) so the 8-bit serves the day
#   S1  the oQ8e on Splash, the 8-bit's four profiles applied and checked
#   S2  accuracy at 500, deterministic, thinking off: reason then code, paired
#       against acc_splash173_8bit_*
#   S3  taskbench agent and code through the profiles, against
#       task_splash173_8bit_agent and task_splash173_coder
#   S4  reason with thinking on (mmlu_pro, gsm8k), the oQ8e. oMLX's harness
#       caps a thinking answer at max(budget, 8192) tokens, close to
#       qwen-reason's 8,192-token thinking budget; capped answers score wrong
#   S5  the same thinking-on suites on the 8-bit, the paired control
#
# Every suite of 500 uploads to omlx.ai (FINDINGS §11). The EXIT trap restores
# the shipped lineup and runs doctor, however the run ends.
set -u
cd "$(dirname "$0")/.." || exit 1
START=${1:-1800}
B=Qwen3.8-27B-8bit
D=DaisyRose-27B-oQ8e-mtp
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
acc() {  # label group model [extra args]
  local label=$1 group=$2 model=$3; shift 3
  python3 -u bench/accuracy.py "$group" --label "$label" --model "$model" \
    --samples 500 --batch 8 "$@" || note "accuracy $label FAILED"
}
task() {  # model label
  python3 -u bench/taskbench.py run --model "$1" --label "$2" --repeats 5 \
    || note "taskbench $2 FAILED"
}
unload() {  # model...
  python3 - "$@" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:]:
    try:
        o.unload(m)
    except Exception as e:
        print(f"  unload {m}: {str(e)[:160]}")
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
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

finish() {
  note "restore shipped state"
  reset_daisy
  python3 -u bench/restore_lineup.py  # waits for an idle queue before any reload (§60)
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_daisy_round.json
  python3 bench/run_plan.py clear
  note "end"
}

note "S0: wait for $START"
while [ "$(date +%H%M)" -lt "$START" ]; do sleep 60; done
trap finish EXIT

python3 bench/run_plan.py start daisy-round \
  --step "daisy_oq8e_reason|$D|mmlu_pro,gsm8k,mathqa|500" \
  --step "daisy_oq8e_code|$D|humaneval,mbpp,livecodebench|500" \
  --step "daisy_oq8e_reason_think|$D|mmlu_pro,gsm8k|500" \
  --step "splash173_8bit_reason_think|$B|mmlu_pro,gsm8k|500"

note "S1: the oQ8e on Splash"
unload "$B"
python3 -u bench/set_variant.py apply splash --model "$D" || { note "S1 Splash FAILED"; exit 1; }
python3 -u profiles/apply.py --model "$D" || note "S1 profiles FAILED"

note "S2: accuracy, thinking off"
acc daisy_oq8e_reason reason "$D"
acc daisy_oq8e_code code "$D"

note "S3: taskbench"
task "$D:qwen-agent" daisy_oq8e_task_agent
task "$D:qwen-code" daisy_oq8e_task_code

note "S4: reason, thinking on, the oQ8e"
acc daisy_oq8e_reason_think reason "$D" --thinking --suites mmlu_pro gsm8k

note "S5: reason, thinking on, the 8-bit"
reset_daisy
python3 -u bench/set_variant.py apply splash_262k || { note "S5 8-bit FAILED"; exit 1; }
acc splash173_8bit_reason_think reason "$B" --thinking --suites mmlu_pro gsm8k
