#!/bin/bash
# Backlog A15, 2026-11-28: can the 6-bit oQ6 build of the 27B take the 8-bit's
# roles on Splash, and does the memory it frees put the oQ4e on Splash beside
# it and gemma-26B-A4B (A14's blocker)? oMLX 0.8.4, Splash 1.7.3.
#
#   S0  wait for the download; the 8-bit is unloaded for the whole round
#   S1  the oQ6 on Splash: serving, the 8-bit's profiles applied to it and
#       checked, temperature 0 repeatability, throughput against
#       tp_splash173_8bit
#   S2  the oQ4e on Splash beside the oQ6 and gemma-26B-A4B, 3 rounds of 16k
#   S3  accuracy at 500, deterministic, thinking off: reason then code,
#       paired against acc_splash173_8bit_*; taskbench agent and code against
#       task_splash173_8bit_agent and task_splash173_coder
#
# Every suite of 500 uploads to omlx.ai (FINDINGS §11). The EXIT trap restores
# every model's shipped engine, reloads the lineup and runs doctor, however the
# run ends.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
O6=Qwen3.8-27B-oQ6
OQ=Qwen3.8-27B-oQ4e-mtp
FAST=gemma-4-26B-A4B-it-oQ6e-mtp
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
unload() {  # model...
  python3 - "$@" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:]:
    try:
        o.unload(m)
    except Exception as e:
        print(f"  unload {m}: {e}")
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}

finish() {
  note "restore shipped state"
  oq_mlx
  python3 - "$O6" "$B" "$FAST" "$OQ" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.update_settings({"external_engine": None, "dflash_draft_model": None}, sys.argv[1])
    o.unload(sys.argv[1])
except Exception as e:
    print("  oQ6:", e)
for m in (*sys.argv[2:], "Qwen3-Embedding-0.6B-8bit", "Qwen3-Reranker-0.6B-mxfp8"):
    o.load(m)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set oq4e --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a15_round.json
  python3 bench/run_plan.py clear
  note "end"
}
trap finish EXIT

python3 bench/run_plan.py start a15-round \
  --step "a15_oq6_reason|$O6|mmlu_pro,gsm8k,mathqa|500" \
  --step "a15_oq6_code|$O6|humaneval,mbpp,livecodebench|500"

note "S0: download"
python3 - "mlx-community/$O6" "$O6" <<'PY' || { note "S0 download FAILED"; exit 1; }
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
t = o.wait_for_download(sys.argv[1])
print("  download:", t.get("status"), t.get("error") or "")
for _ in range(20):
    if any(m["id"] == sys.argv[2] for m in o.models()):
        print("  registered:", sys.argv[2]); break
    time.sleep(15)
else:
    sys.exit(f"  {sys.argv[2]} not registered after download")
PY
unload "$B"

note "S1: the oQ6 on Splash 1.7.3"
variant splash "$O6" || exit 1
python3 -u profiles/apply.py --model "$O6" || note "S1 profiles FAILED"
python3 -u bench/engine_checks.py oq6_splash_profiles --model "$O6" \
  || note "S1 checks FAILED"
python3 - "$O6" <<'PY'
# The deterministic suites assume temperature 0 repeats (FINDINGS §50, §52).
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
m = sys.argv[1]
code = [{"role": "user", "content": "Write a Python function "
         "longest_palindromic_subsequence(s: str) -> int. Reply with the code only."}]
outs = [o.chat(code, model=m, temperature=0, max_tokens=2048,
               chat_template_kwargs={"enable_thinking": False})
        ["choices"][0]["message"].get("content") or "" for _ in range(3)]
r = {"label": "oq6_splash_greedy", "model_id": m, "runs": len(outs),
     "identical": len(set(outs)) == 1, "lengths": [len(x) for x in outs], "outputs": outs}
Omlx.save("check_oq6_splash_greedy", r)
print("  temperature 0 identical:", r["identical"], r["lengths"])
PY
python3 -u bench/throughput.py tp_a15_oq6_splash --model "$O6" --batch 2 4 \
  || note "S1 throughput FAILED"

note "S2: the oQ4e on Splash beside the oQ6 and gemma-26B-A4B"
if variant splash "$OQ"; then
  python3 -u bench/coexist.py --models "$O6" "$OQ" "$FAST" --label coexist_a15_oq6_oq4e \
    || note "S2 coexist FAILED"
fi
oq_mlx
unload "$OQ"

note "S3: accuracy and taskbench, the oQ6 on Splash"
acc a15_oq6_reason reason "$O6"
acc a15_oq6_code code "$O6"
task "$O6:qwen-agent" a15_oq6_agent
task "$O6:qwen-code" a15_oq6_code
