#!/usr/bin/env python3
"""The `fast` role's own jobs, each with an answer a script can check.

`fast`'s contract (proxy/litellm-config.yaml) is high-volume exploring,
summaries, titles and tool-driven steps. The Qwen4 trial (§64) decided it on
competitive programming, which is none of those (docs/METHOD.md, role specs).
This measures the jobs themselves, on generated material so every model sees
the same input and every answer has one right reading:

  explore   a generated 12-file Python repository in context; where a function
            or constant is defined, a constant's value, which functions call
            a given one, and two-hop questions (callers of callers, the
            constant beside a function)
  diff      a generated diff with eight changes (two each of renames, changed
            constants, added parameters, removed functions) summarised in at
            most 50 words: each change
            named, the length kept, no identifier the diff does not contain
  compact   a generated agent session compacted into notes of at most 100
            words: each of ten planted facts (paths, port, limit, failing
            test, decision, error code, owner, version, open item) still there, the length kept
  title     a session title of at most 6 words that names the key subject

Every checkable fact is one item, so two models pair item by item (about 160
items per repeat). Rows are written as `task_<label>.json` in taskbench's
format, so `bench/taskbench.py compare` pairs runs and lists deterministic
flips. Tool steps are the tool-schema suite's job (`bench/toolschema.py`).

    PROXY_BASE=http://127.0.0.1:8001 PROXY_KEY=... python3 bench/fastbench.py run \\
        --model gemma-4-26B-A4B-it-oQ6e-mtp:g4m-agent --label fast_g4m --repeats 3
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import taskbench as tb  # noqa: E402
from versions import stamp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEED = 20261206

VERBS = ("load", "parse", "store", "fetch", "render", "validate", "merge", "flush",
         "encode", "resolve", "index", "prune")
NOUNS = ("order", "invoice", "ledger", "batch", "token", "report", "cursor",
         "shipment", "profile", "quota", "manifest", "snapshot")
MODULES = ("api", "db", "cache", "auth", "billing", "export", "jobs", "search",
           "metrics", "mailer", "storage", "sync")


# ------------------------------------------------------------------ explore

def make_repo(rng: random.Random) -> dict:
    """12 modules, 4 functions each, one constant each, calls across modules."""
    names = rng.sample([f"{v}_{n}" for v in VERBS for n in NOUNS], 48)
    files, defs = {}, {}
    for i, mod in enumerate(MODULES):
        fns = names[i * 4:(i + 1) * 4]
        const = f"{mod.upper()}_{rng.choice(['LIMIT', 'TIMEOUT', 'RETRIES', 'BATCH'])}"
        files[f"app/{mod}.py"] = {"fns": fns, "const": (const, rng.randint(2, 900))}
        for f in fns:
            defs[f] = f"app/{mod}.py"
    calls: dict[str, list[str]] = {}
    for f, path in defs.items():
        pool = [g for g, p in defs.items() if p != path]
        calls[f] = sorted(rng.sample(pool, rng.randint(1, 2)))
    return {"files": files, "defs": defs, "calls": calls}


def repo_text(repo: dict) -> str:
    out = []
    for path, spec in repo["files"].items():
        c, v = spec["const"]
        lines = [f"# {path}", f"{c} = {v}", ""]
        for f in spec["fns"]:
            body = "\n".join(f"    {g}(item)" for g in repo["calls"][f])
            lines += [f"def {f}(item):", f'    """{f.replace("_", " ").capitalize()}."""',
                      body, "    return item", ""]
        out.append("\n".join(lines))
    return "\n".join(out)


def explore_items(repo: dict, rng: random.Random) -> list[dict]:
    text = repo_text(repo)
    ctx = f"Here is a small repository.\n\n```python\n{text}\n```\n\n"
    callers: dict[str, list[str]] = {}
    for f, gs in repo["calls"].items():
        for g in gs:
            callers.setdefault(g, []).append(f)
    items = []
    for f in rng.sample(sorted(repo["defs"]), 6):
        items.append({"id": f"explore-def-{f}", "job": "explore", "kind": "path",
                      "prompt": ctx + f"Which file defines the function {f}? Answer with the path only.",
                      "expect": repo["defs"][f]})
    for path in rng.sample(sorted(repo["files"]), 4):
        c, v = repo["files"][path]["const"]
        items.append({"id": f"explore-const-{c}", "job": "explore", "kind": "number",
                      "prompt": ctx + f"What value is {c} set to? Answer with the number only.",
                      "expect": str(v)})
    multi = sorted((g for g, fs in callers.items() if len(fs) >= 2))
    for g in rng.sample(multi, min(5, len(multi))):
        items.append({"id": f"explore-callers-{g}", "job": "explore", "kind": "set",
                      "prompt": ctx + f"List every function that calls {g}. Answer with the "
                                      f"function names only, comma-separated.",
                      "expect": sorted(callers[g]), "asked": g})
    # Two hops: callers of the callers, the question an explore agent asks
    # before a refactor.
    for g in rng.sample(multi, min(5, len(multi))):
        direct = set(callers.get(g, []))
        hop2 = sorted({h for f in direct for h in callers.get(f, [])} - direct - {g})
        if hop2:
            items.append({"id": f"explore-hop2-{g}", "job": "explore", "kind": "set",
                          "prompt": ctx + f"Which functions call a function that calls {g}? "
                                          f"Leave out any function that calls {g} directly. "
                                          f"Answer with the function names only, "
                                          f"comma-separated.",
                          "expect": hop2, "asked": g})
    # Two hops through a file: the constant in the file that defines a function.
    for f in rng.sample(sorted(repo["defs"]), 4):
        c, v = repo["files"][repo["defs"][f]]["const"]
        items.append({"id": f"explore-constof-{f}", "job": "explore", "kind": "number",
                      "prompt": ctx + f"What is the value of the constant defined in the same "
                                      f"file as {f}? Answer with the number only.",
                      "expect": str(v)})
    return items


# ------------------------------------------------------------------ diff

def make_diff(rng: random.Random, n: int) -> dict:
    """Eight changes in one file: two renames, two constants, two new
    parameters, two removals, among unchanged functions."""
    mod = rng.choice(MODULES)
    pool = rng.sample([f"{v}_{x}" for v in VERBS for x in NOUNS], 10)
    ren, par, rem, keep = pool[0:2], pool[2:4], pool[4:6], pool[6:10]
    news = [f"{r.split('_')[0]}_{rng.choice(NOUNS)}_v2" for r in ren]
    consts = [f"{mod.upper()}_{s}" for s in rng.sample(["TIMEOUT", "LIMIT", "RETRIES", "BATCH"], 2)]
    olds = [rng.randint(5, 60) for _ in consts]
    vals = [rng.randint(61, 900) for _ in consts]
    params = rng.sample(["dry_run", "strict", "retries", "since", "force", "region"], 2)
    lines = [f"--- a/app/{mod}.py", f"+++ b/app/{mod}.py", "@@ -1,48 +1,41 @@"]
    for c, o, v in zip(consts, olds, vals):
        lines += [f"-{c} = {o}", f"+{c} = {v}"]
    lines.append("")
    blocks = []
    for old, new in zip(ren, news):
        blocks.append([f"-def {old}(item):", f"+def {new}(item):", "     return item", ""])
    for f, prm in zip(par, params):
        blocks.append([f"-def {f}(item):", f"+def {f}(item, {prm}=None):", "     return item", ""])
    for f in rem:
        blocks.append([f"-def {f}(item):", "-    return item", ""])
    for f in keep:
        blocks.append([f" def {f}(item):", "     return item", ""])
    rng.shuffle(blocks)
    for b in blocks:
        lines += b
    facts = ([(f"rename-old{i}", o) for i, o in enumerate(ren)]
             + [(f"rename-new{i}", nw) for i, nw in enumerate(news)]
             + [(f"const{i}", c) for i, c in enumerate(consts)]
             + [(f"value{i}", str(v)) for i, v in enumerate(vals)]
             + [(f"param{i}", prm) for i, prm in enumerate(params)]
             + [(f"removed{i}", f) for i, f in enumerate(rem)])
    return {"n": n, "diff": "\n".join(lines), "facts": facts,
            "identifiers": set(pool) | set(news) | set(consts) | set(params) | {"item"}}


def diff_items(spec: dict) -> list[dict]:
    prompt = ("Summarise what this diff changes, in at most 50 words. Name every "
              "identifier involved, including new parameter names, and give new "
              f"constant values.\n\n```diff\n{spec['diff']}\n```")
    base = f"diff{spec['n']}"
    items = [{"id": f"{base}-{k}", "job": "diff", "kind": "contains", "prompt": prompt,
              "expect": v, "group": base} for k, v in spec["facts"]]
    items.append({"id": f"{base}-length", "job": "diff", "kind": "max_words", "prompt": prompt,
                  "expect": 50, "group": base})
    items.append({"id": f"{base}-no-invented", "job": "diff", "kind": "no_invented",
                  "prompt": prompt, "expect": sorted(spec["identifiers"]), "group": base})
    return items


# ------------------------------------------------------------------ compact

def make_session(rng: random.Random, n: int) -> dict:
    """An agent session with ten facts the next step needs, among chatter."""
    mod = rng.choice(MODULES)
    path = f"app/{mod}/{rng.choice(NOUNS)}_{rng.choice(['service', 'handler', 'worker'])}.py"
    path2 = f"tests/{mod}/test_{rng.choice(NOUNS)}.py"
    port = str(rng.choice([8443, 9091, 7070, 6380, 5433]))
    limit = str(rng.choice([64, 128, 256, 512]))
    test = f"test_{rng.choice(VERBS)}_{rng.choice(NOUNS)}_{rng.choice(['retries', 'timeout', 'empty'])}"
    lib_a, lib_b = rng.sample(["httpx", "aiohttp", "requests", "urllib3"], 2)
    todo = f"TODO-{rng.randint(100, 999)}"
    err = f"E{rng.randint(1000, 9999)}"
    owner = rng.choice(["Okafor", "Lindqvist", "Marchetti", "Haddad"])
    version = f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}"
    chatter = ("Assistant: I read the module and its tests; nothing there bears on the "
               "bug, so I moved on.\nTool(read_file): 180 lines, mostly logging setup.\n")
    turns = [
        f"User: The {mod} service drops connections under load since release {version}. "
        f"Please look into it.",
        "Assistant: I'll search the code for the connection pool.",
        f"Tool(search): matches in {path}, lines 40-88.", chatter * 4,
        f"Assistant: The pool listens on port {port}; the client side times out first.",
        f"Tool(run_tests): 1 failed: {test} in {path2}", chatter * 3,
        f"Tool(logs): repeated error {err}: pool exhausted at {limit} connections.",
        "User: Should we switch HTTP clients?",
        f"Assistant: I compared them; we will use {lib_a} instead of {lib_b}, because it "
        f"supports connection limits per host.", chatter * 4,
        f"User: {owner} owns the {mod} service; ask before merging.",
        f"User: Leave the metrics change for later and file it as {todo}.",
        "Assistant: Noted.", chatter * 2,
    ]
    facts = [("path", path), ("testfile", path2), ("port", port), ("limit", limit),
             ("test", test), ("decision", lib_a), ("todo", todo), ("error", err),
             ("owner", owner), ("version", version)]
    return {"n": n, "text": "\n".join(turns), "facts": facts, "subject": mod}


def compact_items(spec: dict) -> list[dict]:
    prompt = ("Compact this agent session into notes for continuing the work, at most "
              f"100 words. Keep what the next step needs.\n\n{spec['text']}")
    base = f"compact{spec['n']}"
    items = [{"id": f"{base}-{k}", "job": "compact", "kind": "contains", "prompt": prompt,
              "expect": v, "group": base} for k, v in spec["facts"]]
    items.append({"id": f"{base}-length", "job": "compact", "kind": "max_words",
                  "prompt": prompt, "expect": 100, "group": base})
    return items


def title_items(spec: dict) -> list[dict]:
    prompt = ("Write a title for this session, at most 6 words, no quotes.\n\n"
              + spec["text"])
    return [{"id": f"title{spec['n']}", "job": "title", "kind": "title",
             "prompt": prompt, "expect": spec["subject"]}]


def build_items(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    items = explore_items(make_repo(rng), rng)
    for n in range(5):
        items += diff_items(make_diff(rng, n))
    for n in range(4):
        items += compact_items(make_session(rng, n))
    for n in range(10):
        items += title_items(make_session(rng, 100 + n))
    return items


# ------------------------------------------------------------------ scoring

IDENT = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b|\b[A-Z]+(?:_[A-Z0-9]+)+\b")


def score(item: dict, text: str) -> tuple[bool, str]:
    t = text.strip()
    k, want = item["kind"], item["expect"]
    if k == "path":
        paths = re.findall(r"app/\w+\.py", t)
        return bool(paths) and paths[-1] == want, (paths[-1] if paths else t[:40])
    if k == "number":
        nums = re.findall(r"\d+", t)
        return bool(nums) and nums[-1] == want, (nums[-1] if nums else t[:40])
    if k == "set":
        # A model may restate the function it was asked about; that is not an answer.
        got = sorted(set(re.findall(r"\b[a-z]+_[a-z]+\b", t)) - {item.get("asked")})
        return got == want, ",".join(got)[:80]
    if k == "contains":
        return want in t, ""
    if k == "max_words":
        n = len(t.split())
        return n <= want, f"{n} words"
    if k == "no_invented":
        invented = sorted(set(IDENT.findall(t)) - set(want))
        return not invented, ",".join(invented)[:80]
    if k == "title":
        words = t.strip("\"' ").split()
        return len(words) <= 6 and want.lower() in t.lower(), f"{len(words)} words"
    raise ValueError(k)


# ------------------------------------------------------------------ run

def cmd_run(args) -> int:
    items = build_items()
    if args.only:
        items = [i for i in items if i["job"] in args.only]
    # One request per distinct prompt; every item on that prompt is scored from it.
    prompts: dict[str, list[dict]] = {}
    for it in items:
        prompts.setdefault(it["prompt"], []).append(it)
    print(f"model={args.model}  prompts={len(prompts)}  items={len(items)}  "
          f"repeats={args.repeats}  proxy={tb.PROXY}\n")
    rows = []
    for rep in range(args.repeats):
        for prompt, its in prompts.items():
            msg, usage, wall = tb.complete(args.model, prompt, None, args.max_tokens)
            text = "" if msg is None else (msg.get("content") or "")
            for it in its:
                if msg is None:
                    ok, ran, detail = False, False, str(usage)[:120]
                else:
                    ok, detail = score(it, text)
                    ran = True
                rows.append({"id": it["id"], "cat": it["job"], "rep": rep, "ok": ok, "ran": ran,
                             "reason": "pass" if ok else ("fail" if ran else "http_error"),
                             "detail": detail[:200],
                             "completion_tokens": (usage or {}).get("completion_tokens", 0),
                             "wall_s": round(wall, 2)})
            flags = "".join("." if r["ok"] else "x" for r in rows[-len(its):])
            print(f"  rep{rep} {its[0]['job']:8s} {its[0]['id'][:26]:26s} {wall:5.1f}s  {flags}")
    by_job: dict[str, list] = {}
    for r in rows:
        by_job.setdefault(r["cat"], []).append(r)
    print()
    for job, rs in by_job.items():
        print(f"  {job:8s} {sum(r['ok'] for r in rs):>4}/{len(rs)}")
    total = sum(r["ok"] for r in rows)
    walls = [r["wall_s"] for r in rows]
    print(f"  TOTAL    {total:>4}/{len(rows)}   median wall per request "
          f"{statistics.median(walls):.1f}s")
    out = {"label": args.label, "model": args.model, "suite": "fastbench", "seed": SEED,
           "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "repeats": args.repeats, "rows": rows}
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / f"task_{args.label}.json"
    p.write_text(json.dumps(stamp(out, "fastbench"), indent=2))
    print(f"saved -> {p.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--max-tokens", type=int, default=1024)
    r.add_argument("--only", nargs="+", choices=["explore", "diff", "compact", "title"])
    args = ap.parse_args()
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
