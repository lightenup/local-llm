#!/usr/bin/env python3
"""How far a quantised build's next-token predictions sit from the bf16 original.

Accuracy suites see a quantisation loss only once it flips answers in one
direction, and 500 questions resolve about 8.7 points (FINDINGS §28). The 6-bit
oQ6 rewrote 29% of the 8-bit's reasoning answers and still scored level (§56),
so the suites cannot rank builds that close. This measures the loss before it
reaches an answer: run the bf16 checkpoint and each build over the same text,
compare the full next-token distributions position by position.

    ref      bf16 once: store its top-K log-probabilities per position
    compare  each build: KL(bf16 || build) against the stored reference
    selftest the vectorised KL against the plain-Python one, random data

Per build it reports, overall and per corpus source:

  kl_mean, kl_median, kl_p90, kl_p99, kl_p999, kl_max   nats per token
  top1_agree    share of positions whose most likely token matches bf16's;
                below 100% is where greedy decoding can take another path
  dnll          mean NLL of the actual next token minus bf16's (log PPL ratio)

The corpus is text none of the builds wrote: GSM8K's human step solutions,
MMLU-Pro questions with their keyed answer, HumanEval prompts and LiveCodeBench
statements, each as a chat turn; this repo's Python as plain code; and one
contiguous 32k-token stretch of docs/FINDINGS.md to show whether the loss grows
with depth. Short items are packed into sequences of up to SEQ_LEN tokens and
every sequence is fed in STEP-token slices through one prompt cache, so memory
stays flat at any length.

KL needs the reference's whole distribution; storing 152k floats per position
is not practical, so the reference keeps its top K and the rest is one tail
bucket: KL = sum_top p (log p - log q) + p_tail (log p_tail - log q_tail). The
top 64 hold all but a sliver of the mass on almost every position; the tail
term keeps the estimate a lower bound on the true KL rather than a guess.

This runs the weights on MLX in-process, not through oMLX or Splash: it
measures the build, not the engine (Splash adds int8 KV on top). The reference
is a cache, regenerable, kept untracked in results/kld_cache/; the comparison
JSON in results/ is the record.

Must run under oMLX's own interpreter (mlx, mlx_lm, numpy, its eval datasets):

    PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages \\
    /Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3.11 \\
        bench/kld.py ref --model <path to the bf16 build> --name qwen38_27b
    ... bench/kld.py compare --ref qwen38_27b --model <path> --label kld_oq6
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from versions import stamp  # noqa: E402
RESULTS = ROOT / "results"
CACHE = RESULTS / "kld_cache"
OMLX = Path("/Applications/oMLX.app/Contents/Resources")

TOP_K = 64
SEQ_LEN = 4096
STEP = 1024
LONG_LEN = 32768
SKIP = 16  # first positions of each sequence carry almost no context
SOURCES = {"gsm8k": 150, "mmlu_pro": 150, "humaneval": 164, "livecodebench": 100}
DEPTH_BUCKETS = (1024, 4096, 16384, 32768)


# ---- pure Python: the formula and the summary, testable without MLX ---------

def kl_topk(ref_lp: list[float], cand_lp: list[float]) -> float:
    """KL(ref || cand) over ref's top-K ids plus one tail bucket.

    ref_lp: the reference's log-probs of its top K tokens.
    cand_lp: the candidate's log-probs of the same K tokens.
    """
    kl = sum(math.exp(r) * (r - c) for r, c in zip(ref_lp, cand_lp))
    p_tail = max(1.0 - sum(math.exp(r) for r in ref_lp), 0.0)
    q_tail = max(1.0 - sum(math.exp(c) for c in cand_lp), 1e-12)
    if p_tail > 1e-12:
        kl += p_tail * (math.log(p_tail) - math.log(q_tail))
    return kl


def percentile(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list, q in [0, 1]."""
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[i]


def model_name(path: str) -> str:
    """The hub-style name (org/model) of a local model directory, so the
    published record carries no home-directory path."""
    parts = Path(path).parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else path


def summarise(kl: list[float], agree: list[bool], dnll: list[float]) -> dict:
    s = sorted(kl)
    n = len(s)
    return {
        "positions": n,
        "kl_mean": round(sum(s) / n, 6) if n else None,
        "kl_median": round(percentile(s, 0.5), 6),
        "kl_p90": round(percentile(s, 0.9), 6),
        "kl_p99": round(percentile(s, 0.99), 6),
        "kl_p999": round(percentile(s, 0.999), 6),
        "kl_max": round(s[-1], 6) if n else None,
        "top1_agree": round(sum(agree) / n, 6) if n else None,
        "dnll": round(sum(dnll) / n, 6) if n else None,
    }


# ---- corpus ----------------------------------------------------------------

def build_corpus(tok) -> list[dict]:
    """[{source, ids}] — packed chat turns, plain code, one long stretch."""
    import asyncio
    sys.path.insert(0, str(OMLX))
    from omlx.eval import BENCHMARKS

    def chat(user: str, assistant: str | None = None) -> list[int]:
        msgs = [{"role": "user", "content": user}]
        if assistant is not None:
            msgs.append({"role": "assistant", "content": assistant})
        return tok.apply_chat_template(msgs, tokenize=True,
                                       add_generation_prompt=assistant is None)

    def items(name: str, n: int) -> list[dict]:
        return asyncio.run(BENCHMARKS[name]().load_dataset(sample_size=n))

    turns: dict[str, list[list[int]]] = {s: [] for s in SOURCES}
    for it in items("gsm8k", SOURCES["gsm8k"]):
        turns["gsm8k"].append(chat(it["question"], it["answer_text"]))
    for it in items("mmlu_pro", SOURCES["mmlu_pro"]):
        choices = it["choices"]
        if isinstance(choices, str):
            choices = ast.literal_eval(choices)
        body = it["question"] + "\n" + "\n".join(
            f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
        turns["mmlu_pro"].append(chat(body, f"The answer is ({it['answer']})."))
    for it in items("humaneval", SOURCES["humaneval"]):
        turns["humaneval"].append(tok.encode(it["prompt"]))
    for it in items("livecodebench", SOURCES["livecodebench"]):
        turns["livecodebench"].append(chat(it["description"]))

    corpus = []
    for source, ts in turns.items():
        seq: list[int] = []
        for t in ts:
            if seq and len(seq) + len(t) > SEQ_LEN:
                corpus.append({"source": source, "ids": seq})
                seq = []
            seq = seq + t[:SEQ_LEN]
        if seq:
            corpus.append({"source": source, "ids": seq})

    code = "\n\n".join(p.read_text() for p in sorted((ROOT / "bench").glob("*.py"))
                       if p.name != "kld.py")
    ids = tok.encode(code)
    for i in range(0, min(len(ids), 8 * SEQ_LEN), SEQ_LEN):
        corpus.append({"source": "code", "ids": ids[i:i + SEQ_LEN]})

    ids = tok.encode((ROOT / "docs/FINDINGS.md").read_text())
    corpus.append({"source": "long", "ids": ids[:LONG_LEN]})
    return corpus


# ---- MLX -------------------------------------------------------------------

def log_probs(model, ids: list[int]):
    """Yield (start, log-probs [n, V] float32) slice by slice through one cache."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    for s in range(0, len(ids) - 1, STEP):
        x = mx.array(ids[s:min(s + STEP, len(ids) - 1)])[None]
        logits = model(x, cache=cache)[0].astype(mx.float32)
        yield s, logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def kl_vectorised(ref_lp, cand_at_ids):
    """The kl_topk formula over [n, K] arrays (mlx)."""
    import mlx.core as mx
    p = mx.exp(ref_lp)
    kl = mx.sum(p * (ref_lp - cand_at_ids), axis=-1)
    p_tail = mx.maximum(1.0 - mx.sum(p, axis=-1), 0.0)
    q_tail = mx.maximum(1.0 - mx.sum(mx.exp(cand_at_ids), axis=-1), 1e-12)
    tail = mx.where(p_tail > 1e-12,
                    p_tail * (mx.log(mx.maximum(p_tail, 1e-12)) - mx.log(q_tail)), 0.0)
    return kl + tail


def load(path: str):
    from mlx_lm import load as mlx_load
    t0 = time.time()
    model, tok = mlx_load(path)
    print(f"  loaded {path} in {time.time() - t0:.0f}s", flush=True)
    return model, tok


def cmd_ref(args) -> int:
    import mlx.core as mx
    import numpy as np
    model, tok = load(args.model)
    corpus = build_corpus(tok)
    if args.limit:  # a smoke run: a few sequences from every source
        kept, seen = [], {}
        for c in corpus:
            seen[c["source"]] = seen.get(c["source"], 0) + 1
            if seen[c["source"]] <= args.limit:
                kept.append(c)
        corpus = kept
    CACHE.mkdir(parents=True, exist_ok=True)
    out: dict[str, np.ndarray] = {}
    meta = {"model": model_name(args.model), "top_k": TOP_K, "seq_len": SEQ_LEN, "step": STEP,
            "sequences": [], "built": datetime.now(timezone.utc).isoformat()}
    t0 = time.time()
    for n, seq in enumerate(corpus):
        ids = seq["ids"]
        top_ids, top_lp, nll = [], [], []
        for s, lp in log_probs(model, ids):
            k_ids = mx.argpartition(-lp, TOP_K - 1, axis=-1)[:, :TOP_K]
            k_lp = mx.take_along_axis(lp, k_ids, axis=-1)
            nxt = mx.array(ids[s + 1:s + 1 + lp.shape[0]])[:, None]
            nl = -mx.take_along_axis(lp, nxt, axis=-1)[:, 0]
            mx.eval(k_ids, k_lp, nl)
            top_ids.append(np.array(k_ids, dtype=np.int32))
            top_lp.append(np.array(k_lp, dtype=np.float32))
            nll.append(np.array(nl, dtype=np.float32))
        out[f"ids_{n}"] = np.array(ids, dtype=np.int32)
        out[f"topid_{n}"] = np.concatenate(top_ids)
        out[f"toplp_{n}"] = np.concatenate(top_lp)
        out[f"nll_{n}"] = np.concatenate(nll)
        meta["sequences"].append({"source": seq["source"], "tokens": len(ids)})
        print(f"  ref {n + 1}/{len(corpus)} {seq['source']:13} {len(ids):6} tokens "
              f"[{time.time() - t0:.0f}s]", flush=True)
    np.savez_compressed(CACHE / f"{args.name}.npz", **out)
    (CACHE / f"{args.name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  saved {CACHE / args.name}.npz: {len(corpus)} sequences, "
          f"{sum(s['tokens'] for s in meta['sequences'])} tokens", flush=True)
    return 0


def cmd_compare(args) -> int:
    import mlx.core as mx
    import numpy as np
    meta = json.loads((CACHE / f"{args.ref}.json").read_text())
    ref = np.load(CACHE / f"{args.ref}.npz")
    model, _tok = load(args.model)
    kl_all: dict[str, list[float]] = {}
    agree_all: dict[str, list[bool]] = {}
    dnll_all: dict[str, list[float]] = {}
    depth: dict[int, list[float]] = {b: [] for b in DEPTH_BUCKETS}
    t0 = time.time()
    for n, info in enumerate(meta["sequences"]):
        ids = ref[f"ids_{n}"].tolist()
        top_id, top_lp, ref_nll = ref[f"topid_{n}"], ref[f"toplp_{n}"], ref[f"nll_{n}"]
        src = info["source"]
        for s, lp in log_probs(model, ids):
            m = lp.shape[0]
            r_id = mx.array(top_id[s:s + m])
            r_lp = mx.array(top_lp[s:s + m])
            c_at = mx.take_along_axis(lp, r_id, axis=-1)
            kl = kl_vectorised(r_lp, c_at)
            ref_top1 = mx.take_along_axis(r_id, mx.argmax(r_lp, axis=-1)[:, None], axis=-1)[:, 0]
            agree = mx.argmax(lp, axis=-1) == ref_top1
            nxt = mx.array(ids[s + 1:s + 1 + m])[:, None]
            dn = -mx.take_along_axis(lp, nxt, axis=-1)[:, 0] - mx.array(ref_nll[s:s + m])
            mx.eval(kl, agree, dn)
            pos = np.arange(s, s + m)
            keep = pos >= SKIP
            kl_l = np.array(kl)[keep].tolist()
            kl_all.setdefault(src, []).extend(kl_l)
            agree_all.setdefault(src, []).extend(np.array(agree)[keep].tolist())
            dnll_all.setdefault(src, []).extend(np.array(dn)[keep].tolist())
            if src == "long":
                for p, v in zip(pos[keep].tolist(), kl_l):
                    depth[next(b for b in DEPTH_BUCKETS if p < b)].append(v)
        print(f"  compare {n + 1}/{len(meta['sequences'])} {src:13} [{time.time() - t0:.0f}s]",
              flush=True)
    every_kl = [v for vs in kl_all.values() for v in vs]
    every_ag = [v for vs in agree_all.values() for v in vs]
    every_dn = [v for vs in dnll_all.values() for v in vs]
    result = {
        "label": args.label,
        "model": model_name(args.model),
        "reference": model_name(meta["model"]),
        "reference_cache": args.ref,
        "method": {"top_k": TOP_K, "seq_len": SEQ_LEN, "step": STEP, "skip": SKIP,
                   "engine": "MLX in-process (mlx_lm), not oMLX or Splash"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summarise(every_kl, every_ag, every_dn),
        "by_source": {s: summarise(kl_all[s], agree_all[s], dnll_all[s]) for s in kl_all},
        "long_by_depth": {f"<{b}": summarise(v, [True] * len(v), [0.0] * len(v))
                          for b, v in depth.items() if v},
    }
    (RESULTS / f"{args.label}.json").write_text(json.dumps(stamp(result, "kld"), indent=2) + "\n")
    s = result["summary"]
    print(f"  {args.label}: KL mean {s['kl_mean']} median {s['kl_median']} p99 {s['kl_p99']} "
          f"top1 {s['top1_agree']:.4f} dNLL {s['dnll']}", flush=True)
    return 0


def cmd_selftest(_args) -> int:
    import random
    import mlx.core as mx
    rng = random.Random(0)
    worst = 0.0
    for _ in range(200):
        logits = [rng.gauss(0, 3) for _ in range(500)]
        noisy = [x + rng.gauss(0, 0.3) for x in logits]
        lz = math.log(sum(math.exp(x) for x in logits))
        lq = math.log(sum(math.exp(x) for x in noisy))
        ref_lp_full = [x - lz for x in logits]
        cand_lp_full = [x - lq for x in noisy]
        top = sorted(range(500), key=lambda i: -ref_lp_full[i])[:TOP_K]
        r = [ref_lp_full[i] for i in top]
        c = [cand_lp_full[i] for i in top]
        py = kl_topk(r, c)
        vec = kl_vectorised(mx.array([r]), mx.array([c])).item()
        exact = sum(math.exp(a) * (a - b) for a, b in zip(ref_lp_full, cand_lp_full))
        worst = max(worst, abs(py - vec))
        assert py <= exact + 1e-6, (py, exact)  # the tail bucket only loses detail
    print(f"selftest ok: vectorised vs Python max diff {worst:.2e}; top-K KL <= exact KL")
    return 0 if worst < 1e-4 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--model", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--limit", type=int, default=0, help="sequences per source (smoke run)")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--label", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args()
    return {"ref": cmd_ref, "compare": cmd_compare, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
