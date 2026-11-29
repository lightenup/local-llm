#!/bin/bash
# Backlog A15 S3 taskbench again. The round's runs went to LiteLLM, which has
# no route for the oQ6, and every call failed (http_error). Both arms now go
# to llm_queue directly, so neither passes through LiteLLM; the 8-bit's
# controls are rerun the same way rather than taken from splash173.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
O6=Qwen3.8-27B-oQ6
QUEUE_BASE="http://127.0.0.1:8001"
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
PROXY_KEY=$(python3 -c "import sys; sys.path.insert(0, 'bench'); from omlx_client import API_KEY; print(API_KEY)")
export PROXY_BASE="$QUEUE_BASE" PROXY_KEY
task() {  # model label
  python3 -u bench/taskbench.py run --model "$1" --label "$2" --repeats 5 \
    || note "taskbench $2 FAILED"
}

finish() {
  note "restore shipped state"
  python3 - "$O6" "$B" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.update_settings({"external_engine": None, "dflash_draft_model": None}, sys.argv[1])
try:
    o.unload(sys.argv[1])
except Exception as e:
    print("  unload oQ6:", e)
o.load(sys.argv[2])
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a15_taskbench.json
  note "end"
}
trap finish EXIT

python3 -u bench/set_variant.py apply splash --model "$O6" || exit 1
note "taskbench, alternating arms, through llm_queue"
task "$B:qwen-agent" a15_8bit_agent_q
task "$O6:qwen-agent" a15_oq6_agent_q
task "$B:qwen-code" a15_8bit_code_q
task "$O6:qwen-code" a15_oq6_code_q
