#!/bin/bash
# The Qwen4 trial (backlog A18) under the reworked method: the three challenge
# cards written 2026-12-06 in docs/challenges/, run as written.
#   fast      fastbench 5 repeats gemma then Qwen4; speed probe and tool-schema
#             Qwen4 then gemma (A B B A)
#   reasoner  mmlu_pro and gsm8k at 500, thinking on, answer budget 32,768:
#             the 8-bit, then Qwen4
#   long      longctx_hard at 131k and 262k: the 8-bit with the lineup loaded,
#             then Qwen4 alone with q4-long's cap lifted
# The homelab gateway is stopped. The EXIT trap puts q4-long's cap back,
# restores the shipped lineup and runs doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
G=gemma-4-26B-A4B-it-oQ6e-mtp
Q=Qwen4-35B-A3B-oQ4e-mtp
KEY=$(python3 -c "import sys; sys.path.insert(0, 'bench'); from omlx_client import API_KEY; print(API_KEY)")
export PROXY_BASE="http://127.0.0.1:8001" PROXY_KEY="$KEY"
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
cap() {  # max_context_window for q4-long; a profile PUT replaces its settings
  python3 - "$Q" "$1" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    stored = next(p for p in o.list_profiles(sys.argv[1]) if p["name"] == "longctx")
    o.update_profile("longctx", sys.argv[1],
                     settings={**stored["settings"], "max_context_window": int(sys.argv[2])})
    print(f"  q4-long max_context_window={sys.argv[2]}")
except Exception as e:
    print(f"  cap {sys.argv[2]}: {str(e)[:160]}")
PY
}
unload() {  # model ids, or none for everything loaded
  python3 - "$@" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:] or [x["id"] for x in o.models() if x.get("loaded")]:
    try:
        o.unload(m)
    except Exception as e:
        print(f"  unload {m}: {str(e)[:120]}")
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}
probe() {  # served id, label
  python3 -u bench/mlxserve_gate.py --base http://127.0.0.1:8000 --omlx-key \
    --model "$1" --arms default --version-cmd "true" --label "$2" || note "probe $2 FAILED"
}

finish() {
  note "restore shipped state"
  cap 131072
  unload
  python3 -u bench/restore_lineup.py
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set qwen4 --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a18_cards.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start a18-cards \
  --step "card_reason_8bit|$B|mmlu_pro,gsm8k|500" \
  --step "card_reason_q4|$Q|mmlu_pro,gsm8k|500"
python3 -u bench/restore_lineup.py

note "fast: gemma fastbench"
python3 -u bench/fastbench.py run --model "$G:g4m-agent" --label card_fast_g4m --repeats 5 \
  || note "fastbench gemma FAILED"
note "fast: Qwen4 fastbench, probe, tool-schema"
unload "$G"
python3 -u bench/fastbench.py run --model "$Q:q4-agent" --label card_fast_q4 --repeats 5 \
  || note "fastbench Qwen4 FAILED"
probe "$Q:q4-agent" card_probe_q4
python3 -u bench/toolschema.py run --model "$Q:q4-agent" --label card_tools_q4 --repeats 5 \
  || note "toolschema Qwen4 FAILED"
note "fast: gemma probe, tool-schema"
unload "$Q"
python3 -u bench/restore_lineup.py
probe "$G:g4m-agent" card_probe_g4m
python3 -u bench/toolschema.py run --model "$G:g4m-agent" --label card_tools_g4m --repeats 5 \
  || note "toolschema gemma FAILED"

note "reasoner: the 8-bit, thinking on, 32k answers"
python3 -u bench/accuracy.py reason --label card_reason_8bit --model "$B" --samples 500 \
  --batch 8 --thinking --max-tokens 32768 --suites mmlu_pro gsm8k || note "reason 8-bit FAILED"
note "reasoner: Qwen4, thinking on, 32k answers"
unload "$G"
python3 -u bench/accuracy.py reason --label card_reason_q4 --model "$Q" --samples 500 \
  --batch 8 --thinking --max-tokens 32768 --suites mmlu_pro gsm8k || note "reason Qwen4 FAILED"

note "long: the 8-bit at 131k and 262k"
unload "$Q"
python3 -u bench/restore_lineup.py
python3 -u bench/longctx_hard.py run --model "$B:qwen-long" --lengths 131072 262144 \
  --label card_long_8bit || note "long 8-bit FAILED"
note "long: Qwen4 alone at 131k and 262k"
unload
cap 1048576
python3 -u bench/longctx_hard.py run --model "$Q:q4-long" --lengths 131072 262144 \
  --label card_long_q4 || note "long Qwen4 FAILED"
