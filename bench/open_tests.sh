#!/bin/bash
# The open tests after FINDINGS §63 and §64, one unattended run:
#   S1  the 8-bit's reason suites with thinking on, on Splash 1.7.6 (METHOD
#       Open 1), paired against splash173_8bit_reason_think (§59)
#   S2  Qwen4-35B-A3B-oQ4e with thinking on: reason, then code, to see whether
#       §64's code and reason losses are a thinking-off artefact
#   S3  bench/longctx_hard.py (METHOD Open 2): the 8-bit through qwen-long at
#       32k to 262k, then the oQ4e alone through q4-long at 32k to 1M, same
#       facts and questions per length, so the two pair question by question
#   S4  the oQ4e alone on oMLX, then on Splash 1.7.6 run outside oMLX with
#       RadixArk's DFlash2 draft (oMLX 0.8.5 will not route Qwen4 to Splash),
#       through the same streamed 16k probe (bench/mlxserve_gate.py)
# The homelab gateway is stopped for the run. trust_remote_code stays on for
# the oQ4e. The EXIT trap stops Splash, puts q4-long's cap back, restores the
# shipped lineup and runs doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
G=gemma-4-26B-A4B-it-oQ6e-mtp
Q=Qwen4-35B-A3B-oQ4e-mtp
MODELS="$HOME/.omlx/models"
SPLASH_PORT=8100
SPLASH_PID=
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
acc() {  # label group model [extra args]
  local label=$1 group=$2 model=$3; shift 3
  python3 -u bench/accuracy.py "$group" --label "$label" --model "$model" \
    --samples 500 --batch 8 "$@" || note "accuracy $label FAILED"
}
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
splash_up() {  # model-dir: start Splash outside oMLX, wait for it to serve
  splash serve --model "mlx-community/$(basename "$1")" --model-dir "$1" \
    --draft-model "$MODELS/RadixArk/Qwen4-35B-A3B-Dflash2" --language-only \
    --offline --host 127.0.0.1 --port "$SPLASH_PORT" --max-context 262144 \
    > "results/splash_standalone_$(basename "$1").log" 2>&1 &
  SPLASH_PID=$!
  for _ in $(seq 1 90); do
    sleep 10
    kill -0 "$SPLASH_PID" 2>/dev/null || { note "Splash exited on $(basename "$1")"; SPLASH_PID=; return 1; }
    curl -sf "http://127.0.0.1:$SPLASH_PORT/v1/models" >/dev/null && return 0
  done
  note "Splash not serving after 15 min on $(basename "$1")"
  splash_down
  return 1
}
splash_down() {
  [ -n "$SPLASH_PID" ] || return 0
  kill "$SPLASH_PID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$SPLASH_PID" 2>/dev/null || break; sleep 2; done
  SPLASH_PID=
}

finish() {
  note "restore shipped state"
  splash_down
  cap 131072
  unload
  python3 -u bench/restore_lineup.py
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set qwen4 --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_open_tests.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start open-tests \
  --step "splash176_8bit_reason_think|$B|mmlu_pro,gsm8k|500" \
  --step "a18_q4_reason_think|$Q|mmlu_pro,gsm8k|500" \
  --step "a18_q4_code_think|$Q|humaneval,mbpp,livecodebench|500"
python3 -u bench/restore_lineup.py

note "S1: the 8-bit, reason, thinking on"
acc splash176_8bit_reason_think reason "$B" --thinking --suites mmlu_pro gsm8k

note "S2: Qwen4 oQ4e, thinking on"
unload "$G"
acc a18_q4_reason_think reason "$Q" --thinking --suites mmlu_pro gsm8k
acc a18_q4_code_think code "$Q" --thinking

note "S3: longctx_hard, the 8-bit to 262k"
unload "$Q"
python3 -u bench/restore_lineup.py
python3 -u bench/longctx_hard.py run --model "$B:qwen-long" \
  --lengths 32768 65536 131072 262144 --label longhard_8bit || note "longhard 8-bit FAILED"

note "S3: longctx_hard, the oQ4e alone to 1M"
unload
cap 1048576
python3 -u bench/longctx_hard.py run --model "$Q:q4-long" \
  --lengths 32768 65536 131072 262144 524288 1048576 --label longhard_oq4e \
  || note "longhard oQ4e FAILED"
cap 131072

note "S4: the oQ4e alone on oMLX, streamed 16k probe"
python3 -u bench/mlxserve_gate.py --base http://127.0.0.1:8000 --omlx-key \
  --model "$Q:q4-agent" --arms default --version-cmd "true" \
  --label a18_probe_oq4e_omlx || note "oMLX probe FAILED"

note "S4: the oQ4e on Splash 1.7.6, outside oMLX"
unload
for build in Qwen4-35B-A3B-oQ4e-mtp Qwen4-35B-A3B-4bit; do
  if splash_up "$MODELS/mlx-community/$build"; then
    python3 -u bench/mlxserve_gate.py --base "http://127.0.0.1:$SPLASH_PORT" \
      --arms default --version-cmd "splash --version" \
      --label "a18_probe_${build#Qwen4-35B-A3B-}_splash" || note "Splash probe $build FAILED"
    splash_down
    break
  fi
done
