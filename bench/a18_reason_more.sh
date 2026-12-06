#!/bin/bash
# The reasoner card's addendum (docs/challenges/2026-12-06-qwen4-reasoner.md):
# mmlu_pro at 1,500, thinking on, 32,768-token answers, Qwen4 then the 8-bit.
# Pooled with the first card run by bench/pool_paired.py afterwards.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
G=gemma-4-26B-A4B-it-oQ6e-mtp
Q=Qwen4-35B-A3B-oQ4e-mtp
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
unload() {
  python3 - "$@" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:]:
    try:
        o.unload(m)
    except Exception as e:
        print(f"  unload {m}: {str(e)[:120]}")
time.sleep(20)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}
finish() {
  note "restore shipped state"
  unload "$Q"
  python3 -u bench/restore_lineup.py
  python3 -u bench/doctor.py --quick --out results/doctor_after_a18_reason_more.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT
python3 bench/run_plan.py start a18-reason-more \
  --step "card_reason2_q4|$Q|mmlu_pro|1500" --step "card_reason2_8bit|$B|mmlu_pro|1500"
python3 -u bench/restore_lineup.py
note "Qwen4, mmlu_pro 1500, thinking on, 32k"
unload "$G"
python3 -u bench/accuracy.py reason --label card_reason2_q4 --model "$Q" --samples 1500 \
  --batch 8 --thinking --max-tokens 32768 --suites mmlu_pro || note "Qwen4 FAILED"
note "the 8-bit, mmlu_pro 1500, thinking on, 32k"
unload "$Q"
python3 -u bench/restore_lineup.py
python3 -u bench/accuracy.py reason --label card_reason2_8bit --model "$B" --samples 1500 \
  --batch 8 --thinking --max-tokens 32768 --suites mmlu_pro || note "8-bit FAILED"
