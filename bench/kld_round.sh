#!/bin/bash
# KL divergence against bf16 for every build of the 27B on disk (bench/kld.py,
# FINDINGS §57). The bf16 reference pass needs ~54 GB of weights in this
# process, so the oMLX models are unloaded first; queue probes may load the
# 8-bit again meanwhile, which costs memory, not correctness (the weights run
# here, in-process). The EXIT trap reloads the shipped lineup and runs doctor.
set -u
cd "$(dirname "$0")/.." || exit 1
P=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH=$P/framework-mlx-base/lib/python3.11/site-packages
PY=$P/cpython-3.11/bin/python3.11
M=$HOME/.omlx/models
REF=qwen38_27b_bf16
note() { printf '\n======== %s  [%s]\n' "$1" "$(date '+%Y-%m-%d %H:%M:%S')"; }

finish() {
  note "restore shipped state"
  python3 - <<'PYX'
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in ("Qwen3.8-27B-8bit", "gemma-4-26B-A4B-it-oQ6e-mtp",
          "Qwen3-Embedding-0.6B-8bit", "Qwen3-Reranker-0.6B-mxfp8"):
    try:
        o.load(m)
    except Exception as e:
        print(f"  load {m}: {e}")
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PYX
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_kld_round.json
  note "end"
}
trap finish EXIT

note "wait for the bf16 download"
python3 - <<'PYX' || { note "download FAILED"; exit 1; }
import sys; sys.path.insert(0, "bench")
from omlx_client import Omlx
t = Omlx().wait_for_download("mlx-community/Qwen3.8-27B-bf16")
print("  download:", t.get("status"), t.get("error") or "")
sys.exit(0 if t.get("status") == "completed" else 1)
PYX

note "unload the oMLX models"
python3 - <<'PYX'
import sys, time; sys.path.insert(0, "bench")
from omlx_client import Omlx
o = Omlx()
for m in [x["id"] for x in o.models() if x.get("loaded")]:
    try:
        o.unload(m)
    except Exception as e:
        print(f"  unload {m}: {e}")
time.sleep(20)  # an unload is not synchronous (backlog A6c)
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PYX

note "reference: bf16"
$PY -u bench/kld.py ref --model "$M/mlx-community/Qwen3.8-27B-bf16" --name $REF \
  || { note "reference FAILED"; exit 1; }

for build in mlx-community/Qwen3.8-27B-8bit mlx-community/Qwen3.8-27B-oQ6 \
             Jundot/Qwen3.8-27B-oQ4e-mtp mlx-community/Qwen3.8-27B-OptiQ-4bit \
             mlx-community/Qwen3.8-27B-4bit; do
  tag=$(basename "$build" | sed 's/^Qwen3.8-27B-//; s/-mtp$//' | tr 'A-Z' 'a-z')
  note "compare: $tag"
  $PY -u bench/kld.py compare --ref $REF --model "$M/$build" --label "kld_27b_$tag" \
    || note "compare $tag FAILED"
done
