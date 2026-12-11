#!/bin/bash
# Backlog D11 step 4: the incumbent's bars and repeat noise at the vendor's
# sampling, through the LiteLLM benchmark entries.
#   repeat   the 8-bit's code suites again (bench-qwen-code); paired against
#            A17's a17_code_8bit, the flips between two runs of one model are
#            the repeat noise the margins of error must cover
#   reasoner mmlu_pro and gsm8k at 500, thinking on, 32,768-token budget
#            (bench-qwen-reason): the reasoner's bar at card sampling
# The homelab gateway keeps running: no timing measure here. The EXIT trap
# restores the shipped lineup and runs the doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

finish() {
  note "restore shipped state"
  python3 -u bench/restore_lineup.py
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_d11_step4.json
}
trap finish EXIT

note "repeat: the 8-bit, code suites at card sampling, second run"
python3 -u bench/accuracy.py code --label d11_code_8bit_b --samples 500 --model "$B" \
  --litellm bench-qwen-code || note "code repeat FAILED"
note "reasoner: the 8-bit, mmlu_pro and gsm8k, thinking at card sampling"
python3 -u bench/accuracy.py reason --label d11_reason_8bit --suites mmlu_pro gsm8k \
  --samples 500 --thinking --max-tokens 32768 --model "$B" \
  --litellm bench-qwen-reason || note "reasoner FAILED"
note "done"
