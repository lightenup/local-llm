#!/bin/bash
# The comparison half of kld_round.sh, against the cached bf16 reference.
# kld_round.sh unloaded the oMLX models for the bf16 pass; a queue probe then
# failed to start the 8-bit on Splash for want of memory, oMLX cached the
# failure, and the 8-bit stayed down until its models were reloaded. Each
# comparison holds one build (15-28 GB), which fits beside the loaded lineup,
# so nothing is unloaded here. The EXIT trap clears any cached load failure
# with oMLX's reload, reloads the lineup and runs doctor.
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
lineup = ("Qwen3.8-27B-8bit", "gemma-4-26B-A4B-it-oQ6e-mtp",
          "Qwen3-Embedding-0.6B-8bit", "Qwen3-Reranker-0.6B-mxfp8")
failed = []
for m in lineup:
    try:
        o.load(m)
    except Exception as e:
        print(f"  load {m}: {str(e)[:160]}")
        failed.append(m)
if failed:  # a cached load failure only clears on reload (oMLX engine_pool)
    print("  reload:", o.post("/admin/api/reload", {}, timeout=300))
    for m in lineup:
        try:
            o.load(m)
        except Exception as e:
            print(f"  load {m} after reload: {str(e)[:160]}")
print("  loaded:", [m["id"] for m in o.models() if m.get("loaded")])
PYX
  python3 -u bench/set_variant.py apply splash_262k
  python3 -u profiles/apply.py --verify-only
  python3 -u bench/doctor.py --quick --out results/doctor_after_kld_compare.json
  note "end"
}
trap finish EXIT

for build in mlx-community/Qwen3.8-27B-8bit mlx-community/Qwen3.8-27B-oQ6 \
             Jundot/Qwen3.8-27B-oQ4e-mtp mlx-community/Qwen3.8-27B-OptiQ-4bit \
             mlx-community/Qwen3.8-27B-4bit; do
  tag=$(basename "$build" | sed 's/^Qwen3.8-27B-//; s/-mtp$//' | tr 'A-Z' 'a-z')
  note "compare: $tag"
  $PY -u bench/kld.py compare --ref $REF --model "$M/$build" --label "kld_27b_$tag" \
    || note "compare $tag FAILED"
done
