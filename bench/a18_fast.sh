#!/bin/bash
# Backlog A18 step 4: Qwen4-35B-A3B-oQ4e against gemma-4-26B-A4B for `fast`,
# both arms in one session (docs/METHOD.md "Deciding"), so no stored arm
# decides anything. Same suites and sizes as the 8-bit's decide runs.
#
# Order A B | B A, one swap each way, so slow drift falls on both arms:
#   S1  gemma: code (humaneval, mbpp, livecodebench at 500)
#   S2  Qwen4 oQ4e on oMLX with MTP: code, reason (mmlu_pro, gsm8k at 500,
#       thinking off), taskbench agent and code through llm_queue (5 repeats),
#       throughput single and batch
#   S3  gemma: reason, taskbench agent and code, throughput
#
# The 8-bit stays loaded throughout; the two candidates take turns in gemma's
# slot (gemma is unloaded for S2, as the gate showed they do not co-reside
# beside the 8-bit). The EXIT trap restores the shipped state.
set -u
cd "$(dirname "$0")/.." || exit 1
G=gemma-4-26B-A4B-it-oQ6e-mtp
Q=Qwen4-35B-A3B-oQ4e-mtp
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
tp() {  # model label
  python3 -u bench/throughput.py "$2" --model "$1" --lengths 1024 4096 16384 65536 \
    --gen 128 --batch 2 4 --corpus code_python --warmup quick || note "throughput $2 FAILED"
}
unload() {
  python3 - "$1" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.unload(sys.argv[1])
except Exception as e:
    print(f"  unload {sys.argv[1]}: {str(e)[:120]}")
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}

finish() {
  note "restore shipped state"
  unload "$Q"
  python3 -u bench/restore_lineup.py
  python3 -u bench/doctor.py --quick --out results/doctor_after_a18_fast.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start a18-fast \
  --step "a18_fast_g4m_code|$G|humaneval,mbpp,livecodebench|500" \
  --step "a18_fast_q4_code|$Q|humaneval,mbpp,livecodebench|500" \
  --step "a18_fast_q4_reason|$Q|mmlu_pro,gsm8k|500" \
  --step "a18_fast_g4m_reason|$G|mmlu_pro,gsm8k|500"

python3 -u bench/restore_lineup.py

note "S1: gemma, code"
acc a18_fast_g4m_code code "$G"

note "S2: Qwen4 oQ4e"
unload "$G"
acc a18_fast_q4_code code "$Q"
acc a18_fast_q4_reason reason "$Q" --suites mmlu_pro gsm8k
task "$Q:q4-agent" a18_fast_q4_agent
task "$Q:q4-code" a18_fast_q4_code
tp "$Q" a18_q4_oq4e
unload "$Q"

note "S3: gemma, reason, taskbench and throughput"
python3 -u bench/restore_lineup.py
acc a18_fast_g4m_reason reason "$G" --suites mmlu_pro gsm8k
task "$G:g4m-agent" a18_fast_g4m_agent
task "$G:g4m-code" a18_fast_g4m_code
tp "$G" a18_g4m
