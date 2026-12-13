#!/bin/bash
# Qwen4 for `long` (backlog A19), as written in
# docs/challenges/2026-12-13-qwen4-long-v6.md. One night, A B B A on long
# test v6, then retrieval for Qwen4 and the swap measured from the shipped
# lineup:
#   the 8-bit run a   lineup loaded, bench-qwen-long          about 1 h 40 m - 3 h 50 m
#   Qwen4 run a, b    alone, bench-q4-long, cap lifted         about 45 - 60 m each
#   the 8-bit run b   lineup restored                          about 1 h 40 m - 3 h 50 m
#   Qwen4 retrieval   alone, 131k and 262k                     about 15 m
#   swap              lineup loaded; Qwen4 262k, then fast and embed reload
# Before starting: the owner has stopped the homelab gateway. A stopped run
# resumes from its checkpoint when the script is started again; a finished
# run (its JSON exists) is skipped. The EXIT trap puts Qwen4 back as it was,
# restores the shipped lineup and runs the doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
Q=Qwen4-35B-A3B-oQ4e-mtp
LENGTHS="131072 262144"
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }
settings() {  # model json-patch; engine settings apply at the next load
  python3 - "$1" "$2" <<'PY'
import json, sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
try:
    o.update_settings(json.loads(sys.argv[2]), sys.argv[1])
    if any(m["id"] == sys.argv[1] and m.get("loaded") for m in o.models()):
        o.unload(sys.argv[1])
    print(f"  {sys.argv[1]} {sys.argv[2]}")
except Exception as e:
    print(f"  {sys.argv[1]} {sys.argv[2]}: {str(e)[:160]}")
PY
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
long() {  # model:profile entry label
  if [ -f "results/$3.json" ]; then echo "  $3 done, skipped"; return; fi
  # shellcheck disable=SC2086
  python3 -u bench/longctx_hard.py run --model "$1" --litellm "$2" --lengths $LENGTHS \
    --label "$3" --resume || note "$3 FAILED"
}

finish() {
  note "restore shipped state"
  cap 131072
  settings "$Q" '{"trust_remote_code": false}'
  unload
  python3 -u bench/restore_lineup.py
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a19_long.json
}
trap finish EXIT

note "LiteLLM: load the benchmark entries"
docker compose -f proxy/docker-compose.yml restart litellm
python3 - <<'PY' || exit 1
import json, os, sys, time, urllib.request
from pathlib import Path
key = os.environ.get("LITELLM_BENCH_KEY") or (Path.home() / ".omlx/litellm_bench_key").read_text().strip()
for _ in range(60):
    try:
        req = urllib.request.Request("http://127.0.0.1:4000/v1/models",
                                     headers={"Authorization": f"Bearer {key}"})
        ids = {m["id"] for m in json.load(urllib.request.urlopen(req, timeout=5))["data"]}
        if {"bench-qwen-long", "bench-q4-long"} <= ids:
            print("  entries up"); sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
print("  bench entries missing after 5 minutes"); sys.exit(1)
PY

note "the 8-bit, run a, lineup loaded"
python3 -u bench/restore_lineup.py
long "$B:qwen-long" bench-qwen-long longhard_v6a19_8bit_a

note "Qwen4, runs a and b, alone"
unload
settings "$Q" '{"trust_remote_code": true}'
python3 -u profiles/apply.py --set qwen4
cap 1048576
long "$Q:q4-long" bench-q4-long longhard_v6a19_q4_a
long "$Q:q4-long" bench-q4-long longhard_v6a19_q4_b

note "Qwen4, retrieval at 131k and 262k"
[ -f results/longctx_a19_q4.json ] || python3 -u bench/longctx_quality.py \
  --model "$Q:q4-long" --lengths 131072 262144 --label longctx_a19_q4 \
  || note "retrieval FAILED"

note "the 8-bit, run b, lineup restored"
unload "$Q"
python3 -u bench/restore_lineup.py
long "$B:qwen-long" bench-qwen-long longhard_v6a19_8bit_b

note "swap from the shipped lineup: Qwen4 at 262k, then fast and embed"
python3 -u bench/restore_lineup.py
python3 -u - "$Q" <<'PY'
import json, sys, time
sys.path.insert(0, "bench")
import longctx_hard as L
from omlx_client import Omlx
o, q = Omlx(), sys.argv[1]
loaded = lambda: [m["id"] for m in o.models() if m.get("loaded")]
calib = json.load(open("results/longhard_v6m_q4_a.json"))["calibration"]
_, qs, sent = L.haystack_set(0)
target = 262144
hay = L.build_haystack(L.lq.chars_for(calib, target - (L.MAX_TOKENS + L.lq.SAFETY_TOKENS + target // 200)), sent)
out = {"before": loaded()}
def timed(name, fn):
    t = time.perf_counter()
    try:
        fn(); out[name] = round(time.perf_counter() - t, 1)
    except Exception as e:
        out[name] = f"{type(e).__name__}: {str(e)[:160]}"
    out[name + "_loaded_after"] = loaded()
    print(f"  {name}: {out[name]}  loaded {out[name + '_loaded_after']}")
timed("qwen4_cold_262k_s", lambda: o.timed_chat(
    L.lq.make_prefix(hay) + [{"role": "user", "content": qs[0]["prompt"]}],
    model=f"{q}:q4-long", max_tokens=64, timeout=2400))
timed("fast_first_answer_s", lambda: o.timed_chat(
    [{"role": "user", "content": "Say ok."}], model="gemma-4-26B-A4B-it-oQ6e-mtp:g4m-agent",
    max_tokens=8, timeout=600))
timed("embed_first_answer_s", lambda: o.post(
    "/v1/embeddings", {"model": "Qwen3-Embedding-0.6B-8bit", "input": "ok"}, timeout=600))
out["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
open("results/a19_swap.json", "w").write(json.dumps(out, indent=2))
PY

note "primary: the v6 reading, Qwen4 - 8-bit"
python3 -u bench/longctx_hard_validate.py v6a19
note "done"
