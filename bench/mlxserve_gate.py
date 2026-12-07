#!/usr/bin/env python3
"""The D3 gate for a model served outside oMLX: mlx-serve, or Splash on its own.

candidate_gate.py drives oMLX's admin API: it loads, unloads and reads the
engine pool. mlx-serve (`brew install ddalcu/mlx-serve/mlx-serve`) is a second
engine with its own process, model store (~/.mlx-serve/models) and memory
guard, and neither guard sees the other's allocations. So this gate assumes
mlx-serve is already serving the candidate, alone, and measures from outside:

  1. what the server says it serves (/v1/models)
  2. what it costs: the server's RSS and the host's wired, compressed and swap
     before the first call and after the last. A memory-mapped table (the
     Flash-Next n-gram file) shows up in RSS only as far as it is touched
  3. a realistic prompt (candidate_gate's 16k corpus) to 512 tokens, streamed,
     so time to first token and decode rate come out separately; the first
     call is kept apart as the cold one, and each call opens with a unique
     line so mlx-serve's prefix cache cannot skip the prefill
  4. completion_tokens on every reply, because §27's headline was a decode
     rate over two tokens

Sampling is fn-agent's (profiles/flashnext.py): temperature 0.3, top_p 0.8,
top_k 20, thinking off, so the wall time compares with §27's 12.45 s median.
`--arms mtp nomtp` sends `enable_mtp` per request; mlx-serve's own docs
disagree on the default, so read the two arms' decode rates, not the flag.

    mlx-serve --model ~/.mlx-serve/models/ORG/REPO --serve --host 127.0.0.1
    python3 bench/mlxserve_gate.py --label mlxserve_gate_fn

Leaves nothing behind but results/<label>.json; starting and stopping the
server is the owner's.
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_gate import corpus  # noqa: E402
from versions import stamp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GIB = 2**30
SAMPLING = {
    "temperature": 0.3,
    "top_p": 0.8,
    "top_k": 20,
    "chat_template_kwargs": {"enable_thinking": False},
}
# Set by --omlx-key, so the same probe can measure a model served by oMLX.
HEADERS: dict[str, str] = {}


def get_json(url: str, timeout: float = 10.0) -> dict:
    """The body as JSON, or {"raw": text} when it does not parse.

    mlx-serve 26.12.1 serves /v1/models with a stray closing brace, so the
    ids are read from the raw text in that case.
    """
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def model_ids(models: dict) -> list[str]:
    if "data" in models:
        return [m["id"] for m in models["data"]]
    return re.findall(r'"id":"([^"]+)","object":"model"', models.get("raw", ""))


def sse_events(lines):
    """The JSON payloads of an OpenAI-style event stream, up to [DONE]."""
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


def decode_rate(completion_tokens: int | None, ttft_s: float | None,
                wall_s: float) -> float | None:
    """Tokens after the first over the time after the first, or None."""
    if not completion_tokens or completion_tokens < 16 or ttft_s is None:
        return None
    gen = wall_s - ttft_s
    return round((completion_tokens - 1) / gen, 1) if gen > 0 else None


def stream_call(base: str, model: str, text: str, max_tokens: int,
                extra: dict, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **SAMPLING,
        **extra,
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **HEADERS})
    t0 = time.time()
    ttft = None
    chunks = 0
    usage: dict = {}
    finish = None
    head = ""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for ev in sse_events(r):
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    chunks += 1
                    if len(head) < 90:
                        head += d.get("content") or ""
                finish = ch.get("finish_reason") or finish
    wall = time.time() - t0
    ct = usage.get("completion_tokens")
    return {
        "ok": True,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": ct,
        "content_chunks": chunks,
        "ttft_s": round(ttft, 2) if ttft is not None else None,
        "wall_s": round(wall, 2),
        "prefill_tps": (round(usage["prompt_tokens"] / ttft, 1)
                        if ttft and usage.get("prompt_tokens") else None),
        "decode_tps": decode_rate(ct, ttft, wall),
        "finish": finish,
        "head": head[:90],
        "usage": usage,
    }


def server_pid(port: int) -> int | None:
    out = subprocess.run(["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def host_memory(pid: int | None) -> dict:
    """RSS of the server and the host's wired, compressed and swap, in GiB."""
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", vm).group(1))

    def pages(label: str) -> float:
        m = re.search(rf"{label}:\s+(\d+)", vm)
        return round(int(m.group(1)) * page / GIB, 2) if m else None

    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                          capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", swap)
    r = {
        "wired_gib": pages("Pages wired down"),
        "compressed_gib": pages("Pages occupied by compressor"),
        "free_gib": pages("Pages free"),
        "swap_used_gib": round(float(m.group(1)) / 1024, 2) if m else None,
    }
    if pid:
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True).stdout.strip()
        r["server_rss_gib"] = round(int(rss) * 1024 / GIB, 2) if rss else None
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:11234")
    ap.add_argument("--model", help="model id; default: the only one served")
    ap.add_argument("--prompt-tokens", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=["mtp", "nomtp"],
                    choices=["mtp", "nomtp", "default"])
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--label", default="mlxserve_gate")
    ap.add_argument("--version-cmd", default="mlx-serve --version",
                    help="recorded as the engine version, e.g. 'splash --version'")
    ap.add_argument("--omlx-key", action="store_true",
                    help="send oMLX's API key, to measure a model oMLX serves")
    args = ap.parse_args()

    port = int(args.base.rsplit(":", 1)[1].split("/")[0])
    out: dict = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "base": args.base}
    if args.omlx_key:
        from omlx_client import API_KEY
        HEADERS["Authorization"] = f"Bearer {API_KEY}"
    try:
        out["version"] = subprocess.run(
            args.version_cmd.split(), capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        out["version"] = None
    out["models"] = get_json(f"{args.base}/v1/models")
    ids = model_ids(out["models"])
    model = args.model or (ids[0] if len(ids) == 1 else None)
    if not model:
        print(f"!! pass --model, the server lists {ids}")
        return 2
    out["model"] = model
    pid = server_pid(port)
    out["memory_before"] = host_memory(pid)
    print(f"model {model}  pid {pid}  {out['memory_before']}")

    text = corpus(args.prompt_tokens)
    arm_extra = {"mtp": {"enable_mtp": True}, "nomtp": {"enable_mtp": False},
                 "default": {}}
    out["calls"] = []
    path = ROOT / f"results/{args.label}.json"
    try:
        plan = [("cold", args.arms[0])] + [
            (f"rep{i}", a) for a in args.arms for i in range(args.reps)]
        for name, arm in plan:
            # mlx-serve keeps a hot prefix cache; a fresh first line makes
            # every call pay the full prefill, as a new client request does
            nonce = f"Request {uuid.uuid4().hex}.\n\n"
            try:
                c = stream_call(args.base, model, nonce + text, args.max_tokens,
                                arm_extra[arm], args.timeout)
            except Exception as e:
                c = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            c.update(call=name, arm=arm, memory=host_memory(pid))
            out["calls"].append(c)
            if c["ok"]:
                print(f"  {arm:6} {name:5} prompt={c['prompt_tokens']} "
                      f"out={c['completion_tokens']} ttft={c['ttft_s']}s "
                      f"wall={c['wall_s']}s decode={c['decode_tps']} t/s "
                      f"finish={c['finish']} rss={c['memory'].get('server_rss_gib')}")
                if (c.get("completion_tokens") or 0) < 16:
                    print("         !! short generation -- do not read a rate off this")
            else:
                print(f"  {arm:6} {name:5} FAILED {c['error'][:200]}")
    finally:
        out["memory_after"] = host_memory(pid)
        path.write_text(json.dumps(stamp(out, "probe"), indent=2))
        print(f"saved -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
