#!/bin/bash
# Backlog A18 step 0, by answers instead of distributions: bench/kld.py loads
# through mlx_lm, which has no qwen4_moe, and oMLX serves Qwen4 only through
# its own load-time patches. So each Qwen4-35B-A3B build runs the reason suites
# (mmlu_pro, gsm8k at 500, thinking off) through oMLX, and the mixed 8-bit is
# the reference arm the others are paired against. The official FP8 cannot be
# the reference: MLX dequantizes it to bf16 on load, ~106 GiB.
#
# The lineup is unloaded for the whole run, since the 8-bit builds do not fit
# beside it. The oQ builds ship Qwen's four Python files, byte-identical to
# Qwen/Qwen4-35B-A3B at 849378c8db; trust_remote_code is set for those models
# only and reset afterwards. The EXIT trap restores the shipped state.
set -u
cd "$(dirname "$0")/.." || exit 1
BUILDS=(Qwen4-35B-A3B-8bit Qwen4-35B-A3B-4bit Qwen4-35B-A3B-oQ4e-mtp
        Qwen4-35B-A3B-6bit Qwen4-35B-A3B-oQ6e-mtp Qwen4-35B-A3B-oQ8e-mtp)
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
setting() {  # model key value
  python3 - "$@" <<'PY'
import json, sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
m, k, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
try:
    Omlx().update_settings({k: v}, m)
except Exception as e:
    print(f"  {m} {k}={v}: {str(e)[:160]}")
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
  for b in "${BUILDS[@]}"; do
    case $b in *oQ*) setting "$b" trust_remote_code false ;; esac
  done
  unload_all
  python3 -u bench/restore_lineup.py
  python3 -u bench/doctor.py --quick --out results/doctor_after_a18_rank.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

steps=()
for b in "${BUILDS[@]}"; do
  steps+=(--step "a18_${b#Qwen4-35B-A3B-}_reason|$b|mmlu_pro,gsm8k|500")
done
python3 bench/run_plan.py start a18-rank "${steps[@]}"

note "unload the lineup"
unload_all
for b in "${BUILDS[@]}"; do
  label="a18_${b#Qwen4-35B-A3B-}_reason"
  note "$b"
  case $b in *oQ*) setting "$b" trust_remote_code true ;; esac
  python3 -u bench/accuracy.py reason --label "$label" --model "$b" \
    --samples 500 --batch 8 --suites mmlu_pro gsm8k || note "accuracy $label FAILED"
  unload_all
done
