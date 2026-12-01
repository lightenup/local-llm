#!/bin/bash
# DaisyRose-27B, 2026-11-30: which of the two 8-bit builds goes on to the
# suites. Both hold RadixArk's checkpoint at ~8.64 bits, so the engine checks
# run first and KL against DaisyRose's own bf16 decides only if both pass.
#
#   S0  wait for the three downloads; the 8-bit is unloaded for the round
#   S1  per build, on Splash 1.7.3 with the 27B's drafter: serving, the
#       8-bit's profiles applied and checked, temperature 0 repeats, a tool
#       call, throughput against tp_splash173_8bit
#   S2  per build, the fallback engine: MLX with in-model MTP, temperature 1
#       distinct and short-prompt decode
#   S3  KL with every oMLX model unloaded: DaisyRose bf16 reference, both
#       builds against it, and DaisyRose bf16 against the Qwen bf16 cache
#
# The EXIT trap resets both builds' engines, reloads the lineup and runs
# doctor, however the run ends.
set -u
cd "$(dirname "$0")/.." || exit 1
P=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH=$P/framework-mlx-base/lib/python3.11/site-packages
PY=$P/cpython-3.11/bin/python3.11
M=$HOME/.omlx/models
B=Qwen3.8-27B-8bit
OQ8=DaisyRose-27B-oQ8e-mtp
NP8=DaisyRose-27B-MLX-8bit
BF=DaisyRose-27B
REF=daisyrose_27b_bf16
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
unload() {  # model...
  python3 - "$@" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:]:
    try:
        o.unload(m)
    except Exception as e:
        print(f"  unload {m}: {str(e)[:160]}")
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
}
reset_engine() {  # model...
  python3 - "$@" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in sys.argv[1:]:
    try:
        o.update_settings({"external_engine": None, "dflash_draft_model": None,
                           "mtp_enabled": False, "max_context_window": None}, m)
        o.unload(m)
    except Exception as e:
        print(f"  reset {m}: {str(e)[:160]}")
PY
}

finish() {
  note "restore shipped state"
  reset_engine "$OQ8" "$NP8"
  python3 -u bench/restore_lineup.py  # waits for an idle queue before any reload (§60)
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_daisy_select.json
  note "end"
}
trap finish EXIT

note "S0: downloads"
for spec in "RadixArk/$BF:$BF" "krisfremen/$OQ8:$OQ8" "netprojects/$NP8:$NP8"; do
  python3 - "${spec%%:*}" "${spec##*:}" <<'PY' || { note "S0 download ${spec%%:*} FAILED"; exit 1; }
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
t = o.wait_for_download(sys.argv[1])
print(f"  {sys.argv[1]}:", t.get("status"), t.get("error") or "")
if t.get("status") != "completed":
    sys.exit(1)
for _ in range(20):
    if any(m["id"] == sys.argv[2] for m in o.models()):
        print("  registered:", sys.argv[2]); break
    time.sleep(15)
else:
    sys.exit(f"  {sys.argv[2]} not registered after download")
PY
done
unload "$B"

for m in "$OQ8" "$NP8"; do
  tag=$(echo "$m" | sed 's/^DaisyRose-27B-//; s/-mtp$//' | tr 'A-Z' 'a-z')

  note "S1: $m on Splash"
  if python3 -u bench/set_variant.py apply splash --model "$m"; then
    python3 -u profiles/apply.py --model "$m" || note "S1 $m profiles FAILED"
    python3 -u bench/engine_checks.py "daisy_${tag}_splash" --model "$m" \
      || note "S1 $m checks FAILED"
    python3 - "$m" "$tag" <<'PY' || note "S1 $m greedy/tool FAILED"
# Temperature 0 repeats (the suites assume it, FINDINGS §50, §52), and a tool
# call comes back as tool_calls through the agent profile.
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
m, tag = sys.argv[1], sys.argv[2]
code = [{"role": "user", "content": "Write a Python function "
         "longest_palindromic_subsequence(s: str) -> int. Reply with the code only."}]
outs = [o.chat(code, model=m, temperature=0, max_tokens=2048,
               chat_template_kwargs={"enable_thinking": False})
        ["choices"][0]["message"].get("content") or "" for _ in range(3)]
tools = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file from the repository.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]
ask = [{"role": "user", "content": "Open README.md and tell me what it says."}]
msg = o.chat(ask, model=f"{m}:qwen-agent", tools=tools, max_tokens=512)["choices"][0]["message"]
calls = msg.get("tool_calls") or []
r = {"label": f"daisy_{tag}_splash_greedy_tool", "model_id": m,
     "identical": len(set(outs)) == 1, "lengths": [len(x) for x in outs],
     "tool_calls": calls, "tool_ok": bool(calls) and
     calls[0]["function"]["name"] == "read_file" and "README" in calls[0]["function"]["arguments"],
     "outputs": outs, "tool_message": msg}
Omlx.save(f"check_daisy_{tag}_splash_greedy_tool", r)
print("  temperature 0 identical:", r["identical"], r["lengths"])
print("  tool call ok:", r["tool_ok"], [c["function"] for c in calls])
PY
    python3 -u bench/throughput.py "daisy_${tag}_splash" --model "$m" \
      || note "S1 $m throughput FAILED"
  else
    note "S1 $m: Splash does not serve it"
  fi

  note "S2: $m on MLX with in-model MTP"
  python3 - "$m" "$tag" <<'PY' || note "S2 $m FAILED"
# The fallback engine if the drafter does not fit. Sampling must survive the
# MTP path: the 8-bit's vlm_mtp decoded greedily (FINDINGS §39).
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
m, tag = sys.argv[1], sys.argv[2]
o.update_settings({"external_engine": None, "dflash_draft_model": None,
                   "mtp_enabled": True, "max_context_window": None}, m)
o.reload_model(m)
river = [{"role": "user", "content":
          "Invent a name for a fictional river and describe it in one sentence."}]
outs, rates = [], []
for _ in range(4):
    t0 = time.time()
    r = o.chat(river, model=m, temperature=1.0, max_tokens=256,
               chat_template_kwargs={"enable_thinking": False})
    outs.append(r["choices"][0]["message"].get("content") or "")
    n = (r.get("usage") or {}).get("completion_tokens") or 0
    rates.append(round(n / (time.time() - t0), 1))
res = {"label": f"daisy_{tag}_mlx_mtp", "model_id": m,
       "settings": {k: o.settings(m).get(k) for k in ("external_engine", "mtp_enabled")},
       "distinct": len(set(outs)), "of": len(outs),
       "wall_tok_per_s": rates, "outputs": outs}
Omlx.save(f"check_daisy_{tag}_mlx_mtp", res)
print("  settings:", res["settings"])
print(f"  temperature 1 distinct: {res['distinct']}/{res['of']}  wall tok/s: {rates}")
PY
  reset_engine "$m"
done

note "S3: KL, every oMLX model unloaded"
unload $(python3 -c "
import sys; sys.path.insert(0, 'bench')
from omlx_client import Omlx
print(' '.join(m['id'] for m in Omlx().models() if m.get('loaded')))")
$PY -u bench/kld.py ref --model "$M/RadixArk/$BF" --name $REF \
  || { note "S3 reference FAILED"; exit 1; }
$PY -u bench/kld.py compare --ref $REF --model "$M/krisfremen/$OQ8" --label kld_daisy_oq8e \
  || note "S3 compare oq8e FAILED"
$PY -u bench/kld.py compare --ref $REF --model "$M/netprojects/$NP8" --label kld_daisy_mlx-8bit \
  || note "S3 compare mlx-8bit FAILED"
# How far the RL moved the checkpoint, against the cached Qwen reference.
$PY -u bench/kld.py compare --ref qwen38_27b_bf16 --model "$M/RadixArk/$BF" --label kld_daisy_bf16_vs_qwen \
  || note "S3 compare bf16 vs qwen FAILED"
