#!/bin/bash
# Backlog A18 step 2 (D3 step 3): can a Qwen4-35B-A3B build take gemma-4-26B's
# place in the lineup and serve? For each candidate, on both engines:
#   - oMLX's MLX path with the build's own MTP head
#   - Splash 1.7.6 with RadixArk's DFlash2 draft (Splash verifies the plain
#     builds only; an oQ build that will not start there is a result too)
# bench/candidate_gate.py with --replaces gemma (load beside the rest of the
# lineup, a 16k prompt, no evictions), then bench/coexist.py alternating the
# 8-bit and the candidate at 16k for 3 rounds.
#
# trust_remote_code is set for the candidates only (Qwen's code, byte-identical
# to Qwen/Qwen4-35B-A3B at 849378c8db). The EXIT trap resets every setting
# touched and restores the shipped lineup.
set -u
cd "$(dirname "$0")/.." || exit 1
CANDS=(Qwen4-35B-A3B-oQ4e-mtp Qwen4-35B-A3B-oQ6e-mtp)
GEMMA=gemma-4-26B-A4B-it-oQ6e-mtp
B=Qwen3.8-27B-8bit
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
settings() {  # model json-patch
  python3 - "$1" "$2" <<'PY'
import json, sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.update_settings(json.loads(sys.argv[2]), sys.argv[1])
    if any(m["id"] == sys.argv[1] and m.get("loaded") for m in o.models()):
        o.unload(sys.argv[1])  # engine settings apply at the next load
except Exception as e:
    print(f"  {sys.argv[1]} {sys.argv[2]}: {str(e)[:160]}")
PY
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
  for c in "${CANDS[@]}"; do
    settings "$c" '{"trust_remote_code": false, "external_engine": null, "dflash_draft_model": null, "mtp_enabled": true}'
  done
  python3 -u bench/restore_lineup.py
  python3 -u bench/doctor.py --quick --out results/doctor_after_a18_gate.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start a18-gate \
  --step "a18_gate_oQ4e_mlx|${CANDS[0]}|gate,coexist|16384" \
  --step "a18_gate_oQ4e_splash|${CANDS[0]}|gate,coexist|16384" \
  --step "a18_gate_oQ6e_mlx|${CANDS[1]}|gate,coexist|16384" \
  --step "a18_gate_oQ6e_splash|${CANDS[1]}|gate,coexist|16384"

# The lineup unloads on its TTLs when idle; gate against the shipped state.
python3 -u bench/restore_lineup.py
for c in "${CANDS[@]}"; do
  s=${c#Qwen4-35B-A3B-}; s=${s%-mtp}
  for eng in mlx splash; do
    note "$c on $eng"
    if [ "$eng" = mlx ]; then
      settings "$c" '{"trust_remote_code": true, "external_engine": null, "dflash_draft_model": null, "mtp_enabled": true}'
    else
      settings "$c" '{"trust_remote_code": true, "external_engine": "splash", "dflash_draft_model": "Qwen4-35B-A3B-Dflash2", "mtp_enabled": false}'
    fi
    python3 -u bench/candidate_gate.py "$c" --replaces "$GEMMA" \
      --label "a18_gate_${s}_${eng}" || note "gate $c $eng FAILED"
    unload "$GEMMA"
    python3 -u bench/coexist.py --models "$B:qwen-agent" "$c" \
      --label "a18_coexist_${s}_${eng}" || note "coexist $c $eng FAILED"
    unload "$c"
    python3 -u bench/restore_lineup.py
  done
done
