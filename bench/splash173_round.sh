#!/bin/bash
# Splash 1.7.3 round, 2026-11-27: does Qwen3.6-35B-A3B take the 8-bit's roles
# (backlog A12), and does the oQ4e move to Splash (A14)? oMLX 0.8.4 throughout.
#
#   S1  Qwen3.6 on Splash: profile checks, retrieval through q36-long at
#       64k/131k and the bare id cold at 262k, taskbench q36-agent/q36-code
#   S2  taskbench controls for the 8-bit on this build: coder, qwen-agent
#   S3  the oQ4e on Splash: profile checks, temperature 0 repeatability,
#       alternation with the 8-bit and gemma-26B-A4B
#   S4  accuracy at 500, deterministic, thinking off, Splash: reason then code
#       for Qwen3.6, the 8-bit and the oQ4e
#   S5  accuracy for the oQ4e on MLX with MTP, the same-build control
#
# Every suite of 500 uploads to omlx.ai (>= 100 questions), approved
# 2026-11-27. No cutoff, approved. The EXIT trap restores every model's
# shipped engine, reloads the lineup and runs doctor, however the run ends.
set -u
cd "$(dirname "$0")/.." || exit 1
Q=Qwen3.6-35B-A3B-MLX-8bit
B=Qwen3.8-27B-8bit
OQ=Qwen3.8-27B-oQ4e-mtp
FAST=gemma-4-26B-A4B-it-oQ6e-mtp
# A haystack no model has seen, so the first request at each length is cold.
SEED=20261128
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
variant() {  # name model
  python3 -u bench/set_variant.py apply "$1" --model "$2" || { note "variant $1 on $2 FAILED"; return 1; }
}
task() {  # model label
  python3 -u bench/taskbench.py run --model "$1" --label "$2" --repeats 5 \
    || note "taskbench $2 FAILED"
}
acc() {  # label group model
  python3 -u bench/accuracy.py "$2" --label "$1" --model "$3" --samples 500 --batch 8 \
    || note "accuracy $1 FAILED"
}
# The oQ4e ships on MLX with MTP; set_variant's plain would switch MTP off.
oq_mlx() {
  python3 - "$OQ" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.update_settings({"external_engine": None, "dflash_draft_model": None,
                   "mtp_enabled": True, "max_context_window": None}, sys.argv[1])
o.reload_model(sys.argv[1])
s = o.settings(sys.argv[1])
print("  oQ4e:", {k: s.get(k) for k in ("external_engine", "mtp_enabled")})
PY
}

finish() {
  note "restore shipped state"
  variant plain "$Q"
  oq_mlx
  python3 - "$Q" "$OQ" "$B" "$FAST" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:3]:
    try:
        o.unload(m)
    except Exception:
        pass
for m in (*sys.argv[3:], "Qwen3-Embedding-0.6B-8bit", "Qwen3-Reranker-0.6B-mxfp8"):
    o.load(m)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set qwen36 --verify-only
  python3 -u profiles/apply.py --set oq4e --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_splash173_round.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start splash173-round \
  --step "splash173_q36_reason|$Q|mmlu_pro,gsm8k,mathqa|500" \
  --step "splash173_8bit_reason|$B|mmlu_pro,gsm8k,mathqa|500" \
  --step "splash173_oq4e_reason|$OQ|mmlu_pro,gsm8k,mathqa|500" \
  --step "splash173_q36_code|$Q|humaneval,mbpp,livecodebench|500" \
  --step "splash173_8bit_code|$B|humaneval,mbpp,livecodebench|500" \
  --step "splash173_oq4e_code|$OQ|humaneval,mbpp,livecodebench|500" \
  --step "mlx084_oq4e_reason|$OQ|mmlu_pro,gsm8k,mathqa|500" \
  --step "mlx084_oq4e_code|$OQ|humaneval,mbpp,livecodebench|500"

note "S1: Qwen3.6 on Splash 1.7.3"
if variant splash "$Q"; then
  python3 -u bench/engine_checks.py q36_splash173_profiles --model "$Q" \
    || note "S1 checks FAILED"
  python3 -u bench/longctx_quality.py --model "$Q:q36-long" --lengths 65536 131072 \
    --seed "$SEED" --label longctx_q36_splash173_profile
  python3 -u bench/longctx_quality.py --model "$Q" --only-length 262144 \
    --seed "$SEED" --label longctx_q36_splash173_262k
  task "$Q:q36-agent" splash173_q36_agent
  task "$Q:q36-code" splash173_q36_code
fi

note "S2: taskbench controls, the 8-bit on Splash 1.7.3"
task coder splash173_coder
task "$B:qwen-agent" splash173_8bit_agent

note "S3: the oQ4e on Splash 1.7.3"
if variant splash "$OQ"; then
  python3 -u bench/engine_checks.py oq4e_splash173_profiles --model "$OQ" \
    || note "S3 checks FAILED"
  python3 - "$OQ" <<'PY'
# Inkling on Splash did not repeat at temperature 0 (FINDINGS §50); the
# deterministic suites assume it does.
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
m = sys.argv[1]
code = [{"role": "user", "content": "Write a Python function "
         "longest_palindromic_subsequence(s: str) -> int. Reply with the code only."}]
outs = [o.chat(code, model=m, temperature=0, max_tokens=2048,
               chat_template_kwargs={"enable_thinking": False})
        ["choices"][0]["message"].get("content") or "" for _ in range(3)]
r = {"label": "oq4e_splash173_greedy", "model_id": m, "runs": len(outs),
     "identical": len(set(outs)) == 1, "lengths": [len(x) for x in outs], "outputs": outs}
Omlx.save("check_oq4e_splash173_greedy", r)
print("  temperature 0 identical:", r["identical"], r["lengths"])
PY
  python3 -u bench/coexist.py --models "$B" "$OQ" "$FAST" --label coexist_oq4e_splash173 \
    || note "S3 coexist FAILED"
fi

note "S4: accuracy on Splash 1.7.3, reason then code"
acc splash173_q36_reason reason "$Q"
acc splash173_8bit_reason reason "$B"
acc splash173_oq4e_reason reason "$OQ"
acc splash173_q36_code code "$Q"
acc splash173_8bit_code code "$B"
acc splash173_oq4e_code code "$OQ"

note "S5: the oQ4e on MLX with MTP, same-build control"
if oq_mlx; then
  acc mlx084_oq4e_reason reason "$OQ"
  acc mlx084_oq4e_code code "$OQ"
fi
