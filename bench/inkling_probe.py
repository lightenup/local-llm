#!/usr/bin/env python3
"""Inkling-2-Mini-oQ4e-mtp: sampling under MTP, and what each thinking control does.

Two questions before any suite is worth running on this checkpoint:

  1. Does sampling survive MTP? oMLX serves inkling2_loop through its VLM
     engine, and §39 found a VLM MTP path that decoded greedily whatever the
     sampler said. Checked here as: 4 runs at the checkpoint's temperature 1.0
     must not all match, and 2 runs at temperature 0 must match. Then the same
     temperature-0 prompt with MTP off, which must give the same text if the
     MTP path is greedy-exact (the 0.8.3 fix the build's uploaders cite).
  2. What turns thinking down? The chat template always emits a
     "Thinking effort level" system turn (default 0.9), so enable_thinking
     false may do nothing. Each control is sent once on a question with a
     checkable answer, then three of them on a short coding task, and the
     reasoning each produced is counted.

Bare model id, no profiles. Leaves mtp_enabled as it found it.
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_info import engine_snapshot  # noqa: E402
from omlx_client import Omlx  # noqa: E402

MODEL = "Inkling-2-Mini-oQ4e-mtp"
RIVER = [{"role": "user", "content":
          "Invent a name for a fictional river and describe it in one sentence."}]
MATH = [{"role": "user", "content": "What is 17 * 23? Answer briefly."}]
# Hard enough that thinking effort shows in the token count, unlike MATH.
CODE = [{"role": "user", "content":
         "Write a Python function longest_palindromic_subsequence(s: str) -> int. "
         "Reply with the code only."}]
CONTROLS = {
    "default": {},
    "enable_thinking_false": {"chat_template_kwargs": {"enable_thinking": False}},
    "effort_none_kwarg": {"chat_template_kwargs": {"reasoning_effort": "none"}},
    "effort_minimal_kwarg": {"chat_template_kwargs": {"reasoning_effort": "minimal"}},
    "effort_low_kwarg": {"chat_template_kwargs": {"reasoning_effort": "low"}},
    "effort_none_top_level": {"reasoning_effort": "none"},
}


def text_of(resp: dict) -> tuple[str, str]:
    msg = resp["choices"][0]["message"]
    return msg.get("reasoning_content") or "", msg.get("content") or ""


def run(o: Omlx, messages, n: int, **kw) -> list[dict]:
    out = []
    for _ in range(n):
        t0 = time.time()
        resp = o.chat(messages, model=MODEL, **kw)
        reasoning, content = text_of(resp)
        u = resp.get("usage") or {}
        out.append({"reasoning": reasoning, "content": content,
                    "completion_tokens": u.get("completion_tokens"),
                    "finish": resp["choices"][0].get("finish_reason"),
                    "wall_s": round(time.time() - t0, 2)})
    return out


def set_mtp(o: Omlx, on: bool) -> None:
    o.update_settings({"mtp_enabled": on}, MODEL)
    try:
        o.unload(MODEL)
    except Exception:
        pass
    time.sleep(3)
    o.load(MODEL)


def corpus_prompt(approx_tokens: int) -> list[dict]:
    from candidate_gate import corpus  # noqa: PLC0415
    return [{"role": "user", "content": corpus(approx_tokens)}]


def decode_ab(o: Omlx, label: str, repeats: int) -> int:
    """Long generations with MTP on and off, alternating, so drift hits both.

    bench/throughput.py generates 128 tokens; agent and code work generates
    hundreds to thousands, and a drafter's acceptance depends on the text.
    """
    started_mtp = bool(o.settings(MODEL).get("mtp_enabled"))
    prompts = {"code_short": CODE, "corpus_16k": corpus_prompt(16384)}
    rows: list[dict] = []
    try:
        for rep in range(repeats):
            for mtp in (True, False):
                set_mtp(o, mtp)
                for name, msgs in prompts.items():
                    run(o, msgs, 1, max_tokens=8, temperature=0.0)  # prefill into cache
                    r = run(o, msgs, 1, max_tokens=4096, temperature=0.0)[0]
                    tps = round(r["completion_tokens"] / r["wall_s"], 1)
                    rows.append({"rep": rep, "mtp": mtp, "prompt": name,
                                 "completion_tokens": r["completion_tokens"],
                                 "wall_s": r["wall_s"], "tok_per_s_wall": tps,
                                 "finish": r["finish"]})
                    print(f"  rep{rep} mtp={mtp!s:<5} {name:<11} "
                          f"{r['completion_tokens']} tok in {r['wall_s']}s = {tps} t/s")
    finally:
        set_mtp(o, started_mtp)
        Omlx.save(f"decode_{label}", {
            "label": label, "model_id": MODEL,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "wall-clock rate after a cached prefill; temperature 0, default effort",
            "rows": rows})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="inkling_probe")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--decode-ab", action="store_true",
                    help="only the long-generation MTP on/off comparison")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    o = Omlx()
    if args.decode_ab:
        return decode_ab(o, args.label, args.repeats)
    started_mtp = bool(o.settings(MODEL).get("mtp_enabled"))
    payload: dict = {"label": args.label, "model_id": MODEL,
                     "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        set_mtp(o, True)
        payload["engine_mtp_on"] = engine_snapshot(o, MODEL)
        hot = run(o, RIVER, 4, max_tokens=args.max_tokens, temperature=1.0)
        cold = run(o, RIVER, 2, max_tokens=args.max_tokens, temperature=0.0)
        keys = [(r["reasoning"], r["content"]) for r in hot]
        payload["sampling_mtp_on"] = {
            "t1_distinct": len(set(keys)), "of": len(keys),
            "t0_identical": (cold[0]["reasoning"], cold[0]["content"])
                            == (cold[1]["reasoning"], cold[1]["content"]),
            "t1_runs": hot, "t0_runs": cold,
        }
        print(f"MTP on: t=1.0 {len(set(keys))}/4 distinct; "
              f"t=0 identical={payload['sampling_mtp_on']['t0_identical']}")

        rows = {}
        for name, kw in CONTROLS.items():
            try:
                r = run(o, MATH, 1, max_tokens=args.max_tokens, temperature=0.0, **kw)[0]
                rows[name] = {"reasoning_chars": len(r["reasoning"]),
                              "answer_has_391": "391" in r["content"],
                              "completion_tokens": r["completion_tokens"],
                              "finish": r["finish"], "content": r["content"][:200]}
            except Exception as e:  # noqa: BLE001 - an unknown control is a result
                rows[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"  {name:<24} {rows[name]}")
        payload["thinking_controls"] = rows

        code_rows = {}
        for name in ("default", "effort_none_kwarg", "enable_thinking_false"):
            r = run(o, CODE, 1, max_tokens=8192, temperature=0.0, **CONTROLS[name])[0]
            code_rows[name] = {"reasoning_chars": len(r["reasoning"]),
                               "content_chars": len(r["content"]),
                               "has_def": "def longest_palindromic_subsequence" in r["content"],
                               "completion_tokens": r["completion_tokens"],
                               "finish": r["finish"], "wall_s": r["wall_s"]}
            print(f"  code {name:<19} {code_rows[name]}")
        payload["thinking_controls_code"] = code_rows

        set_mtp(o, False)
        payload["engine_mtp_off"] = engine_snapshot(o, MODEL)
        off = run(o, RIVER, 1, max_tokens=args.max_tokens, temperature=0.0)[0]
        payload["greedy_exact"] = {
            "same_as_mtp_on": (off["reasoning"], off["content"])
                              == (cold[0]["reasoning"], cold[0]["content"]),
            "mtp_off_run": off,
        }
        print(f"MTP off, t=0, same text as MTP on: {payload['greedy_exact']['same_as_mtp_on']}")
    finally:
        set_mtp(o, started_mtp)
        Omlx.save(f"check_{args.label}", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
