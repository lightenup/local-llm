#!/bin/bash
# gemma for `coder` (backlog A17) under the vendor-settings rule (D11), as
# written in docs/challenges/2026-12-11-gemma-moe-coder.md:
#   primary    humaneval, mbpp, livecodebench at 500, thinking off, each arm
#              through its LiteLLM benchmark entry at its card's sampling:
#              the 8-bit, then the MoE
#   secondary  taskbench and the tool-schema suite through llm_queue with each
#              arm's code profile, 5 repeats: the MoE, then the 8-bit
# Nothing is unloaded between arms. The homelab gateway keeps running (see the
# card). The EXIT trap restores the shipped lineup and runs the doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
G=gemma-4-26B-A4B-it-oQ6e-mtp
KEY=$(python3 -c "import sys; sys.path.insert(0, 'bench'); from omlx_client import API_KEY; print(API_KEY)")
export PROXY_BASE="http://127.0.0.1:8001" PROXY_KEY="$KEY"
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

finish() {
  note "restore shipped state"
  python3 -u bench/restore_lineup.py
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set gemma4moe --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a17_coder.json
}
trap finish EXIT

note "primary: the 8-bit, code suites at card sampling"
python3 -u bench/accuracy.py code --label a17_code_8bit --samples 500 --model "$B" \
  --litellm bench-qwen-code || note "code suites 8-bit FAILED"
note "primary: the MoE, code suites at card sampling"
python3 -u bench/accuracy.py code --label a17_code_g4m --samples 500 --model "$G" \
  --litellm bench-g4m-code || note "code suites MoE FAILED"

note "secondary: taskbench, the MoE then the 8-bit"
python3 -u bench/taskbench.py run --model "$G:g4m-code" --label a17_task_g4m --repeats 5 \
  || note "taskbench MoE FAILED"
python3 -u bench/taskbench.py run --model "$B:qwen-code" --label a17_task_8bit --repeats 5 \
  || note "taskbench 8-bit FAILED"

note "secondary: tool-schema, the MoE then the 8-bit"
python3 -u bench/toolschema.py run --model "$G:g4m-code" --label a17_tools_g4m --repeats 5 \
  || note "toolschema MoE FAILED"
python3 -u bench/toolschema.py run --model "$B:qwen-code" --label a17_tools_8bit --repeats 5 \
  || note "toolschema 8-bit FAILED"
note "done"
