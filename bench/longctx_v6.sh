#!/bin/bash
# Long test v6's validation runs (backlog D11 step 5), as written in
# docs/validation/longctx_hard_v6.md. One night, A B B A:
#   the 8-bit run a   lineup loaded, bench-qwen-long          about 2 h 40 m - 3 h 50 m
#   Qwen4 run a       alone, bench-q4-long, cap lifted         about 45 - 60 m
#   Qwen4 run b       the same                                 about 45 - 60 m
#   the 8-bit run b   lineup restored                          about 2 h 40 m - 3 h 50 m
# Before starting: D11 step 4 has finished (it uses LiteLLM) and the owner has
# stopped the homelab gateway. A run that stops resumes from its checkpoint
# when the script is started again; a finished run (its JSON exists) is
# skipped. The EXIT trap puts Qwen4 back as it was (no trust_remote_code,
# q4-long capped), restores the shipped lineup and runs the doctor.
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
  python3 -u bench/doctor.py --quick --out results/doctor_after_longctx_v6.json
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
long "$B:qwen-long" bench-qwen-long longhard_v6_8bit_a

note "Qwen4, runs a and b, alone"
unload
settings "$Q" '{"trust_remote_code": true}'
python3 -u profiles/apply.py --set qwen4
cap 1048576
long "$Q:q4-long" bench-q4-long longhard_v6_q4_a
long "$Q:q4-long" bench-q4-long longhard_v6_q4_b

note "the 8-bit, run b, lineup restored"
unload "$Q"
python3 -u bench/restore_lineup.py
long "$B:qwen-long" bench-qwen-long longhard_v6_8bit_b

note "criteria"
python3 -u bench/longctx_hard_validate.py v6
note "done"
