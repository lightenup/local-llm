#!/bin/bash
# Backlog A15 S2 again, clean. The first run (coexist_a15_oq6_oq4e) started
# with the 8-bit reloaded by live traffic, and its one eviction came while the
# 8-bit was leaving the pool. This unloads the 8-bit right before the test and
# restores the shipped state afterwards, however the run ends.
set -u
cd "$(dirname "$0")/.." || exit 1
B=Qwen3.8-27B-8bit
O6=Qwen3.8-27B-oQ6
OQ=Qwen3.8-27B-oQ4e-mtp
FAST=gemma-4-26B-A4B-it-oQ6e-mtp
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

finish() {
  note "restore shipped state"
  python3 - "$OQ" "$O6" "$B" "$FAST" <<'PY'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
oq, o6 = sys.argv[1:3]
o.update_settings({"external_engine": None, "dflash_draft_model": None,
                   "mtp_enabled": True, "max_context_window": None}, oq)
o.update_settings({"external_engine": None, "dflash_draft_model": None}, o6)
try:
    o.unload(o6)
except Exception as e:
    print("  unload oQ6:", e)
for m in (*sys.argv[3:], oq, "Qwen3-Embedding-0.6B-8bit", "Qwen3-Reranker-0.6B-mxfp8"):
    o.load(m)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u profiles/apply.py --set oq4e --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_a15_coexist_rerun.json
  note "end"
}
trap finish EXIT

note "S2 rerun: the oQ6 and the oQ4e on Splash, gemma-26B-A4B, the 8-bit unloaded"
python3 -u bench/set_variant.py apply splash --model "$O6" || exit 1
python3 -u bench/set_variant.py apply splash --model "$OQ" || exit 1
python3 - "$B" <<'PY'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
o.unload(sys.argv[1])
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PY
python3 -u bench/coexist.py --models "$O6" "$OQ" "$FAST" --label coexist_a15_oq6_oq4e_clean
