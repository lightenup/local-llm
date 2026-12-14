# Findings: what was measured on this stack, and what it settled

Host: MacBook Pro, **M5 Max**, 40 GPU cores, 128 GB, macOS 26.6.2
Model: `mlx-community/Qwen3.8-27B-8bit` — arch `qwen3_5`, 64 layers, hybrid
attention (3× `linear_attention` + 1× `full_attention`, `full_attention_interval: 4`),
head_dim 256, native context **262,144**, VLM engine, tool parser `qwen3_coder`
Resident: 27.74 GB. Memory-guard ceiling: 115.4 GB.
Date: 2026-09-05, with sections 4 and 8 to 10 revised 2026-09-10 after the
overnight and unattended validation runs. All numbers produced by the scripts in
`bench/`.

---

## 1. Starting state was untuned

| Setting | Was | Problem |
|---|---|---|
| `sampling.max_context_window` | 32,768 | discarded 87% of the model's 262k context |
| `sampling.top_k` | **0** (disabled) | checkpoint's own `generation_config` asks for `top_k: 20` |
| profiles / templates | none | no way to vary behaviour per workload |
| every accelerator | off | ANE prefill, MTP, DFlash, TurboQuant KV all disabled |

Both global defects are fixed (`results/backup/settings.json.orig` holds the original).

---

## 2. Baseline — all accelerators off

`results/tp_baseline.json`, corpus `code_python`, 128 generated tokens.

| prompt | TTFT | prefill t/s | decode t/s | peak GB | GPU |
|---|---|---|---|---|---|
| 1,024 | 1.2 s | 831 | 18.2 | 28.3 | 99.8% |
| 4,096 | 4.6 s | 900 | 18.0 | 29.8 | 99.8% |
| 16,384 | 20.8 s | 788 | 17.3 | 31.7 | 99.7% |
| 65,536 | **112.3 s** | 584 | 15.7 | 39.2 | 99.7% |

GPU was pinned at ~99.8% throughout, i.e. the GPU is the bottleneck and the
ANE was idle.

---

## 3. ANE prefill offload — rejected, with evidence

The GPU being saturated made ANE offload the obvious hypothesis. The bundled
auto-tuner (`bench/ane_tune.py`, `results/ane_tune.json`) swept the split
candidates at seq 2048:

| candidate | prefill t/s |
|---|---|
| **GPU only** | **855.6** |
| Predicted optimum (ANE) | 799.9 / 741.6 |
| Profile-refined optimum (ANE) | 788.5 / 773.8 |

Verdict: `{"enabled": false, "speedup_percent": 0.0, "processing_tps": 833.4}`.

**ANE prefill stays off.** On M5 Max the GPU beats every ANE/CPU split for this
model. This is consistent with oMLX's own startup decision:
`Qwen FA-256 steel patch skipped: NAX GPU, stock SDPA is faster`.

The `ane` variant is kept in `bench/set_variant.py` so the finding stays
re-checkable on future hardware or oMLX versions.

---

## 4. MTP speculative decode — the big win, shipped

`mlx-community/Qwen3.8-27B-MTP-8bit` is the **MTP drafter for this exact
checkpoint**: 425M params, 430 MB of weights, `model_type: qwen3_5_mtp`,
block size 3. oMLX registers it as a helper model and attaches it via
`vlm_mtp_enabled` (the VLM engine path).

`results/tp_mtp.json` vs baseline:

| prompt | decode baseline | decode + MTP | gain |
|---|---|---|---|
| 1,024 | 18.2 | **32.3** | 1.77× |
| 4,096 | 18.0 | **33.2** | 1.84× |
| 16,384 | 17.3 | **34.0** | 1.97× |
| 65,536 | 15.7 | **25.7** | 1.64× |

Prefill is unchanged (expected — drafting only affects decode). Peak memory
+5 GB. GPU utilisation drops to 80–97%, i.e. the drafter fills previously
serialised decode time.

Steady-state check through the served profiles (400-token generation, warmed):

| model id | decode |
|---|---|
| `Qwen3.8-27B-8bit` | 36.2 t/s |
| `Qwen3.8-27B-8bit:qwen-agent` | 39.9 t/s |
| `Qwen3.8-27B-8bit:qwen-code` | 40.2 t/s |

**MTP is enabled on the base model and inherited by all four profiles.**

### The 1.8x is a single-stream effect and vanishes under batching

`results/tp_mtp_batchsweep.json` against `results/tp_plain_batchsweep.json`,
same corpus, 256 generated tokens. Aggregate decode is the sum across streams;
per-stream is what a single caller experiences.

| batch | MTP aggregate | plain aggregate | MTP per stream | plain per stream | MTP gain |
| --- | --- | --- | --- | --- | --- |
| 1 | 31.3 | 18.0 | 31.3 | 18.0 | **1.74x** |
| 2 | 36.0 | 36.5 | 18.0 | 18.25 | 0.99x |
| 4 | 65.4 | 67.2 | 16.35 | 16.8 | 0.97x |
| 8 | 90.9 | 92.2 | 11.36 | 11.53 | 0.99x |

The drafter's entire advantage disappears at batch 2 and never returns. This is
the expected shape rather than a defect: speculative decoding wins by filling
decode slots that a single sequence leaves idle, and a second concurrent sequence
fills them for free. Once the batch does that job, drafting adds verification
work for no gain, which is why the ratio sits marginally below 1.0.

Confirmed independently by the accuracy suites, which ran identical workloads at
batch 8 with MTP on and off: wall-clock ratios of 0.99x to 1.07x across six
suites, median 1.02x.

Two consequences:

- **The shipped configuration is correct for its actual use.** opencode issues
  one request at a time, so the profiles really do get 1.74x.
- **Do not expect MTP to help throughput work.** For batch serving it is neutral
  at best. It is also not worth disabling, since 0.99x is inside noise and
  switching would cost an engine reload.

Batching itself is a genuine aggregate win the drafter cannot provide: plain
decode goes from 18.0 t/s single-stream to 92.2 t/s at batch 8, a 5.1x aggregate,
at the cost of per-stream decode falling to 11.5 t/s. See §8 for why that
aggregate does not survive contact with real HTTP concurrency.

### Why base-model MTP (`mtp_enabled`) is not usable
The 8-bit checkpoint reports:
> Config declares MTP layers but the weight files contain neither `mtp.*`
> tensors nor native nextn layers.

So the in-checkpoint MTP path is unavailable and `import-mtplx` does not apply
(that needs an MTPLX side-car with `mtp.safetensors` + `mtplx_runtime.json`,
which this repo does not ship). The separate drafter is the correct route here.

### The exclusivity constraint that shapes every profile
`omlx/model_settings.py::vlm_mtp_processor_conflicts` disables `vlm_mtp` for any
request needing a logits processor. To keep the 1.8× decode, every profile must
leave these unset or neutral:

- `repetition_penalty` — must be `None` or `1.0`
- `presence_penalty` — must be `None` or `0.0`
- `guided_grammar_enabled` — must be `False`

`thinking_budget_enabled` is **safe** — the MTP path applies it at verify time
via `MTPProcessingSampler`. `min_p: 0.0` was verified safe empirically (the
`qwen-code` measurement above sets it and still gets 40 t/s).

`profiles/definitions.py::validate()` enforces this so it cannot regress.

---

## 5. Context ceiling — full 262,144 confirmed on plain KV

`results/ctx_mtp.json`:

```json
{"measured_tokens": 262144, "verified_tokens": 262144, "applied_tokens": 262144,
 "applied": true, "capped_by": "target", "attempts": 1,
 "prefill_tps": 257.7, "duration_s": 1029.1}
```

`capped_by: "target"` means the probe hit the requested ceiling, **not a memory
limit** — the machine has headroom beyond the model's own native maximum.

Consequence: **TurboQuant 4-bit KV is not required for long context.** That
matters, because `turboquant_kv_enabled` is a load-time variant field; putting it
in only the long-context profile would force a ~28 GB engine reload on every
switch. It stays off, and long context runs on lossless KV.

Honest cost of very long prompts — prefill degrades with length:

| filled to | prefill t/s |
|---|---|
| 6k | 811 |
| 35k | 608 |
| 121k | 284 |
| 262k | 137 (258 avg over the whole fill) |

A full 262k prefill takes ~17 minutes. Long context is for analysis runs, not
interactive use; the prefix cache is what makes repeat queries usable.

---

## 6. Profile architecture

oMLX has two distinct merge paths (`omlx/model_settings.py`):

- `_settings_with_profile_locked` → **universal** fields only, merged per request
- `_runtime_settings_with_profile_locked` → universal **+ model-specific**, and
  model-specific fields are part of the engine load-time variant signature
  (`omlx/engine_pool.py::_variant_signature`)

**Therefore the design rule:** one shared engine variant on the base model,
profiles carry universal fields only. All four profiles report
`has_engine_fields: false`, and a smoke run that exercises all four recorded
**1 engine load total** — confirmed zero-cost switching.

### Shared engine variant (on the base model)

```
qwen35_ane_prefill_enabled : false   (tuner: GPU-only is faster)
turboquant_kv_enabled      : false   (unnecessary; 262k fits on lossless KV)
mtp_enabled                : false   (checkpoint lacks mtp.* weights)
dflash_enabled             : false   (MTP drafter is the better fit)
specprefill_enabled        : false
vlm_mtp_enabled            : true
vlm_mtp_draft_model        : Qwen3.8-27B-MTP-8bit
vlm_mtp_draft_block_size   : 3
max_context_window         : 262144
```

### The four profiles

Sampling starts from Qwen's published guidance and the checkpoint's own
`generation_config` (top_k 20, top_p 0.95): thinking mode 0.6/0.95/20,
non-thinking 0.7/0.8/20. Qwen warns against greedy decoding in thinking mode, so
no profile uses temperature 0.

| served model id | temp | top_p | thinking | ctx | max_tok | for |
|---|---|---|---|---|---|---|
| `Qwen3.8-27B-8bit:qwen-code` | 0.7 | 0.8 | off | 131k | 32k | writing/editing code |
| `Qwen3.8-27B-8bit:qwen-agent` | 0.3 | 0.8 | off | 131k | 8k | tool use, low latency |
| `Qwen3.8-27B-8bit:qwen-reason` | 0.6 | 0.95 | **on**, 8k budget | 131k | 32k | hard reasoning |
| `Qwen3.8-27B-8bit:qwen-long` | 0.3 | 0.9 | off | **262k** | 32k | repo/document analysis |

`qwen-agent` also sets `max_tool_result_tokens: 16384` so one oversized tool
output cannot evict the working context.

Two of these numbers were revised after the profiles met real client use:

- **`qwen-reason` context 65k → 131k.** Agent clients subtract the whole output
  cap from the context window before deciding whether to compact, so a 65,536
  window against `max_tokens: 32768` left only ~33.5k usable and triggered a
  summarisation every few tool calls. 131k restores a working window without
  touching the shared engine variant, since `max_context_window` is universal.
- **`qwen-long` max_tokens 8k → 32k.** The original 8k assumed the output of a
  long-context run is always a summary or a citation list. It is not: the same
  profile is used to write a full document against a whole-repo prompt, and 8k
  truncated it. Prefill still dominates the cost at this prompt size, so a
  larger generation cap changes the total very little.

### Smoke results (`bench/smoke.py`)

| profile | result | evidence |
|---|---|---|
| code | PASS | emitted the requested function, no thinking block leaked |
| agent | PASS | `finish=tool_calls`, `{"city": "Oslo"}`, 1.3 s |
| reason | PASS | 466 reasoning tokens, correct answer (360 km) |
| longctx | PASS | 46,036-token needle-in-haystack retrieved (`84391`) |

---

## 7. Client wiring (opencode)

The profiles are consumed through opencode, whose config is owned by
`~/Development/private/dotfiles/opencode/opencode.json` (symlinked to
`~/.config/opencode/opencode.json`). That repo documents the wiring; the
measurements behind it are here.

- **Profile IDs survive opencode's parser.** opencode splits `provider/model`
  with `split("/", 2)`, so the colon in `Qwen3.8-27B-8bit:qwen-code` is safe. It
  reads only the config `models` map and does no `/v1/models` discovery, so every
  profile has to be listed explicitly.
- **Switching stays free through the client.** After exercising two profiles via
  opencode, the `VLMBatchedEngine loaded` count in `~/.omlx/logs/server.log` was
  unchanged, confirming the shared-variant design holds end to end and not just
  through the admin API.
- **Agents are pinned per profile** (`build`→code, `plan`→reason,
  `explore`/`general`→agent, `title`/`summary`/`compaction`→agent), so the right
  sampling is used without manual switching. Verified from opencode's own
  header: `plan · Qwen3.8-27B-8bit:qwen-reason`.
- **Client timeout had to be raised to 45 minutes.** Prefill at the 262k ceiling
  runs ~137 tok/s, so time-to-first-token on a full long-context prompt is about
  32 minutes. The previous 15-minute `headerTimeout` would have killed it
  mid-prefill, making `qwen-long` unusable at the context it was built for.
- **Vision is real and was switched on.** The checkpoint has
  `language_model_only: false` and 333 `vision_tower.*` tensors, so
  `attachment: true` and the `image` input modality are honest.

### `thinking_budget_enabled` costs the entire MTP win

oMLX's `vlm_mtp_processor_conflicts` docstring states that
`thinking_budget_enabled` is "intentionally absent" from the conflict list,
because the MTP path applies `ThinkingBudgetProcessor` at verify time via
`MTPProcessingSampler`, so "a thinking-budget default no longer forces the
BatchGenerator fallback."

Correct for correctness, wrong for throughput. Measured on the `reason` profile,
400 generated tokens per run, same prompt:

| reason profile setting | decode |
| --- | --- |
| as shipped (`thinking_budget_enabled: True`) | 17.6 t/s |
| `thinking_budget_enabled: False` | **31.9 t/s** |
| `preserve_thinking: False` | 17.7 t/s (no effect) |
| both off | 32.4 t/s |

For comparison, on the same prompt `qwen-code` and `qwen-agent` return 41.8 and
42.8 t/s. So `reason` was running at the plain-decode baseline while every other
profile got the 1.8x, and `thinking_budget_enabled` is the single cause.

The budget exists so a hard prompt cannot spend unbounded tokens thinking;
dropping it doubles throughput but the only remaining guard is
`max_tokens: 32768`, which a runaway thinking episode could consume entirely and
never reach an answer.

The throughput number alone could not decide it, so `bench/thinking_budget_ab.py`
measured the risk the budget covers: four hard prompts, both arms, two repeats,
recording reasoning tokens and whether each run terminated on `stop` rather than
`length`. The decision rule was fixed in advance: the budget comes off only if no
unbudgeted run exceeds 8,192 thinking tokens and none finishes on `length`.

**Result (`results/thinking_budget_ab.json`): the budget stays on.**

| arm | decode (median) | thinking tokens (median) | worst case | truncated | wrong |
| --- | --- | --- | --- | --- | --- |
| budget on | 17.79 t/s | 8,208 | 8,400 | 0 | 0 |
| budget off | 30.38 t/s | 8,641 | **30,149** | **1** | 0 |

Four of eight unbudgeted runs exceeded 8,192 thinking tokens. The failure the
budget exists to prevent happened on the first pass: `algorithm_design` repeat 1
generated all 32,768 tokens, finished on `length`, and never closed its thinking
block, so the response carried no answer at all. Its sibling repeat consumed
30,149 thinking tokens and closed only just inside the cap.

So the cost is real and known (1.7x decode) and it buys protection against a
roughly 1-in-8 total loss on hard prompts. The budget-on arm never came close to
trouble: worst case 8,400 thinking tokens against a 32,768 hard cap. Note that
the on-arm slightly overshoots its own 8,192 budget, because the MTP path applies
the limit at verify time and a whole draft block can land past the boundary.

Sizing note: 8,192 is well chosen rather than lucky. The median hard prompt wants
~8,200 to 8,600 thinking tokens either way, so the budget is not truncating
typical work; it clips only the tail.

### A client-sent temperature was silently overriding every profile

This was a real defect in the setup, found while wiring up Spec Kit, and it made
the sampling column in section 6 fiction for any request coming through opencode.

`_effective_sampling_params` in `server.py` resolves sampling as
**request > model settings > global**:

```python
if req_temperature is not None:
    temperature = req_temperature
elif model_settings and model_settings.temperature is not None:
    temperature = model_settings.temperature
```

opencode always sends a temperature — its documented default is 0 for most
models and 0.55 for Qwen models — so `qwen-code` was not running at 0.7, nor
`qwen-agent` at 0.3. Whatever the client picked won.

The fix is `force_sampling: True` on all four profiles, which takes the other
branch and pins temperature/top_p/top_k to the profile, ignoring the request. It
is a universal field, so it is free, and it is absent from
`vlm_mtp_processor_conflicts`, so MTP is unaffected.

Verified by sending `temperature: 0, top_k: 1, top_p: 1.0` (a greedy request)
three times to `qwen-code` and getting three different sentences. Under the old
behaviour all three would have been identical.

This is the intended contract: the profile *is* the sampling policy, and callers
choose behaviour by selecting a profile rather than by sending knobs. A side
effect worth knowing is that opencode's per-agent `temperature`/`top_p` are now
inert against this provider.

`force_sampling` is deliberately **not** set on the base model, because
`bench/accuracy.py` targets the base model and its `--sampling deterministic`
mode has to keep working.

### `reasoning_parser` is unnecessary on this checkpoint

Worth recording because the opposite was assumed. The concern was that with
thinking enabled, `<think>` blocks would land inline in `content`. Measured
instead:

| mode | `reasoning_content` | `content` | `<think>` in `content` |
| --- | --- | --- | --- |
| non-streaming | 216 chars | 87 chars, clean | no |
| streaming | 191 chars in deltas | 5 chars | no |

The Qwen3.5 chat template exposes `reasoning_content` natively, so oMLX
separates thinking without a parser configured. `reasoning_parser` was therefore
left unset.

Two related facts that were checked while investigating, and that matter if this
is ever revisited: `reasoning_parser` **is** a universal field, so it could be
set per profile at zero cost; and it is **not** an MTP conflict, because the
`xgr.get_builtin_structural_tag` path in `server.py` is gated on
`compiled_grammar is not None`, which only happens when a request asks for
structured output — and such a request already falls back off the MTP path
regardless.

---

## 8. What the validation runs settled

Two runs, both hands-off: `bench/overnight.sh` (~33 h, accuracy and the shipped
variant) and `bench/unattended.sh` (phases A to E, cache and scheduler levers,
concurrency, long-context quality, quantisation). All suites at 500 samples,
batch 8, `--sampling deterministic` unless stated.

The shipped configuration came out of both runs unchanged: `mtp` variant,
`hot_cache_max_size: "0"`, `chunked_prefill: false`, all four profiles verified,
all four smoke checks PASS, zero engine loads during the final check.

### Accuracy floor of the shipped variant

| group | suites |
| --- | --- |
| code | humaneval 93.9, mbpp 80.4, livecodebench 59.8 |
| reason | mmlu_pro 64.0, gsm8k 93.6, mathqa 43.8 |
| general | mmlu 80.0, arc 95.0, hellaswag 93.6, winogrande 80.2, truthfulqa 85.6 |
| safety | safetybench 86.2, bbq 94.8 |

### MTP is output-neutral: the last unvalidated assumption, now closed

Suite scores were never going to settle this. At 500 samples the standard error
on one score is about 2.2 points, so the 95% interval is ±4.4 and the interval on
a *difference* of two scores is about ±6.2 — wider than any regression worth
caring about. But both arms answer the *same* questions, so the arms are paired and the
only informative quantity is the set of questions whose verdict flipped.
`bench/paired_compare.py` does that (McNemar, exact two-sided).

| suite | MTP on | off | questions flipped | net | p |
| --- | --- | --- | --- | --- | --- |
| humaneval | 93.9 | 93.9 | **0** | 0 | 1.0 |
| mbpp | 80.4 | 80.4 | **0** | 0 | 1.0 |
| mmlu_pro | 64.0 | 64.0 | **0** | 0 | 1.0 |
| mathqa | 43.8 | 43.8 | **0** | 0 | 1.0 |
| gsm8k | 93.6 | 92.8 | 8 | +4 to MTP | 0.29 |
| livecodebench | 59.8 | 59.4 | 28 | +2 to MTP | 0.85 |

On four of six suites, 1,664 questions produced **identical verdicts, question for
question**. The two suites that diverged are the two with the longest generations,
both net in MTP's favour, both far from significance. That pattern is accumulated
numerical nondeterminism at batch 8, where batch composition changes reduction
order, and not a lossy decoder: a lossy drafter would have shifted the
short-answer suites too.

**MTP is safe. Shipped as-is.**

### `qwen-code` temperature 0.7 vs 0.3: no measurable difference, keep 0.7

The suite scores looked like a clean win for 0.3, moving the same direction on all
three suites: humaneval 93.9 vs 92.1, mbpp 79.6 vs 78.4, livecodebench 59.2 vs
58.0. The paired test says otherwise.

| suite | 0.7 | 0.3 | 0.7 only | 0.3 only | flipped | p |
| --- | --- | --- | --- | --- | --- | --- |
| humaneval | 92.07 | 93.9 | 2 | 5 | 7 | 0.45 |
| mbpp | 78.4 | 79.6 | 19 | 25 | 44 | 0.45 |
| livecodebench | 58.0 | 59.2 | 51 | 57 | **108** | 0.63 |
| pooled | | | 72 | 87 | 159 | **0.27** |

The important column is the flip count. Temperature churns 108 of 500
livecodebench verdicts, roughly 22% of the suite, and the split is nearly even
(51 against 57). The +1.2 point suite gap is the small net residue of a large
amount of noise, not a signal. Pooled p = 0.27.

**`qwen-code` stays at 0.7**, the Qwen-published default, because nothing was
measured that justifies moving it.

Caveat worth stating: both arms sampled at nonzero temperature, so these flips mix
the temperature effect with plain run-to-run variance and the two cannot be
separated from this data. A repeat of one suite at an unchanged temperature would
size the pure variance floor. It would not change the decision, since the observed
difference is already inside chance.

The wider lesson applies to any future sampling tweak here: a 500-sample suite
score cannot resolve anything smaller than about 2 points, so judge sampling
changes on paired per-question data or not at all.

### Prefix cache, hot cache, chunked prefill and spec-prefill: all dead ends

**In-memory hot cache (`results/cache_ab.json`) does not help and costs 20 GB.**

| arm | cold | repeat (median) | cache hit | after churn |
| --- | --- | --- | --- | --- |
| `hot_cache_max_size: "0"` | 12.58 s | 3.49 s | 0.884 | 3.68 s |
| `hot_cache_max_size: "20GB"` | 14.39 s | 3.96 s | 0.886 | 3.93 s |

Every number is slightly worse with the RAM tier on, and the cache hit fraction
does not move at all. The mechanism is clear once measured: repeats already reuse
88% of their blocks from the SSD tier, and the residual 3.5 s is prefill of the
uncached tail plus generation, not disk reads. There is no disk-read cost left for
a RAM tier to remove. §8's earlier claim that this was "the largest remaining win
for agentic loops" was a plausible hypothesis and it was wrong.

**`chunked_prefill` has no effect**, so it stays off: prefill 686.4 to 701.3 t/s
at 16k, 538.7 to 539.5 at 65k, 386.9 to 389.2 at 131k, TTFT unchanged.

**`specprefill_enabled` has no effect either**, and is marginally negative:
prefill 673.6 vs 686.4 at 16k, 530.4 vs 538.7 at 65k. It did not engage, which is
what was predicted for a dense checkpoint. Stays off.

### Concurrency is prefill-bound, and parallel agents are a bad trade

`results/concurrency.json`, same profile, 8 clients maximum because
`scheduler.max_concurrent_requests` is 8.

| concurrent | aggregate t/s | median latency | p95 latency | scaling efficiency |
| --- | --- | --- | --- | --- |
| 1 | 20.66 | 6.4 s | 6.4 s | 1.00 |
| 2 | 18.15 | 8.2 s | 8.2 s | 0.44 |
| 4 | 24.89 | 13.6 s | 16.2 s | 0.30 |
| 8 | 28.42 | 23.7 s | 31.2 s | 0.17 |

Eight concurrent requests buy 1.38x aggregate throughput and cost 4.9x p95
latency. Two are worse than one.

This looks like it contradicts §4, where the engine reached 5.1x aggregate decode
at batch 8. It does not, and the gap is the finding: **these requests were
prefill-bound, not decode-bound.** Each of the eight clients sent a distinct
~1,035-token prompt with `cached_tokens: 0`, so about 8,300 tokens of prefill at
~500 t/s consumed roughly half the 31 s wall, while the aggregate t/s figure counts
only generated tokens. The engine's decode batching is fine; feeding it eight cold
prompts is what does not scale.

So the lever for parallel agent work is prefix-cache hit rate, not the drafter and
not raising the concurrency limit.

Mixed profiles, one request per profile at once:

- **Zero engine loads.** The shared-variant design of §6 holds under real
  concurrency, not just sequential switching.
- Speedup over running them serially: 1.38x (16.8 s against 23.3 s).
- Per-request slowdown: `reason` 1.68x, `code` 2.87x, `agent` 2.99x,
  `longctx` 3.56x.

### Long-context quality is intact at the full 262k

`results/longctx_quality.json`: needles at five depths (0.05 to 0.95) plus a
multi-hop question at each length.

| target | verified prompt tokens | needles | multi-hop | cache reuse on repeats |
| --- | --- | --- | --- | --- |
| 65,536 | 65,224 | 5/5 | pass | 97% |
| 131,072 | 130,760 | 5/5 | pass | 99% |
| 262,144 | 261,826 | 5/5 | pass | 99% |

15/15 retrieval and 3/3 multi-hop, with no depth penalty anywhere: nothing was
lost in the middle. §5 established that the context *loads* to 262k; this
establishes that the model still *uses* what it loaded, at the full advertised
window rather than half of it.

**This run replaces an earlier one that never reached its targets**, kept as
`results/longctx_quality_uncalibrated.json`. That run assumed a flat 3.1
characters per token and landed at 35,396 / 68,996 / **136,196** tokens, so the
top row tested 136k while reporting 262k, and this section previously claimed
quality above 136k was unmeasured.

The assumption was wrong in shape, not merely in value. Fitting the three lengths
that run recorded gives, exactly to the token:

    tokens = 0.1653855 * chars + 1796

There is a fixed ~1,800-token overhead — 240 section headers, the instruction
text and the chat template — on top of a constant per-character rate, so no single
ratio can hold across lengths: the same build measures 5.74 characters per token
at 65k and 5.97 at 262k purely because that constant amortises. Picking a better
constant would have failed the same way somewhere else.

`bench/longctx_quality.py` therefore no longer assumes a ratio. It sends two small
probes of the real haystack construction, reads `prompt_tokens` back and fits the
line at run time, which costs ~75 s once per run and lands within 8 tokens of a
261,824-token target. That also makes the harness survive a tokenizer change,
which matters because backlog A1 puts a different model behind it. Two related
defects were fixed alongside: haystack length quantised in ~8,256-token steps
(the remainder is now padded to the character), and the console printed engine
knobs while filtering out the `*_enabled: False` switches that made them inert,
so a disabled accelerator read as an enabled one.

Cold prefill, measured on this run, which is the first real 262k timing here:

| prompt tokens | cold prefill | rate |
| --- | --- | --- |
| 65,214 | 118.4 s | 533 t/s |
| 130,750 | 351.7 s | 372 t/s |
| 261,816 | 1,118.9 s (18.7 min) | 234 t/s |

Doubling the prompt costs roughly 0.65–0.70x the prefill rate. Repeat questions at
262k were served in 15–19 s against that 18.7 minutes, at 99.3% cache reuse
(260,096 of 261,816 tokens), which is the strongest evidence yet for §10's
prefix-cache item.

### Sizing the run

The suites were originally going to run at full sample size. Measuring the
bundled datasets first showed that was never an overnight job:

| group | suites | questions at full sample |
| --- | --- | --- |
| code | humaneval 164, mbpp 500, livecodebench 1055 | 1,719 |
| reason | mmlu_pro 12,032, gsm8k 1,319, mathqa 2,985 | 16,336 |
| general | mmlu 14,042, arc 1,172, hellaswag 10,042, winogrande 1,267, truthfulqa 817 | 27,340 |

Across the passes above that is ~101k questions, or 36–44 hours, with the
thinking-enabled reasoning pass alone accounting for 15–20 h. The script now
defaults to `SAMPLES=500`, which gives a standard error near 2.2% — so ±4.4% at
95% on one score, and about ±6.2% on a difference of two — where the full run
buys roughly ±0.9% standard error for 30x the time.

**That estimate said 5–7 hours and the run took ~33.** The error is worth
recording because it will recur otherwise: the estimate scaled from question
counts and assumed suites cost roughly the same per question. They do not.
`livecodebench` averages ~50 s per question, against ~4 s for `mmlu_pro`, because
each question generates a whole program. At 500 samples it alone is ~6.2 h, and
the code group ran four times (shipped, MTP-off, temp 0.7, temp 0.3), so
`livecodebench` accounted for ~25 h of the 33. **Size accuracy runs by measured
seconds per question per suite, never by question count.** The per-suite `time_s`
in every `results/acc_*.json` now makes that possible.

Step 5 adds 1–2 hours on top. It is small in question count (4 prompts × 2 arms
× 2 repeats) but each run deliberately produces a long thinking trace, and the
budget-on arm generates those at the plain-decode 17.6 t/s. The repeats are
there because thinking length is noisy — a trial pair on the same prompt came
back at 411 and 192 tokens — and the decision rule turns on the maximum. It came
in on estimate.

TurboQuant 4-bit KV was dropped from the run entirely: `bench/context.py`
reached the full 262,144 ceiling without it and stopped at `capped_by:
"target"` rather than memory, so it has no problem left to solve here.

### What failed, and the harness bugs the runs exposed

- **Phase B1 lost both batch sweeps** on a bad argument: the script passed
  `--batch 1 2 4 8` and oMLX's `BenchmarkRequest` accepts only 2, 4 and 8. The
  single-stream row the harness always emits alongside is the batch-1 point, so
  there was never a reason to ask for batch 1. Fixed and re-run; the numbers are
  in §4.
- **`bench/throughput.py` was silently discarding every batch measurement.**
  Batch rows report `pp_tps`, `tg_tps` and `avg_ttft_ms`, while single rows report
  `processing_tps`, `gen_tps` and `ttft_ms`. The summariser read only the
  single-row names, so batch rows came out with `decode_tps: null` even though the
  values were sitting in the stored `raw` payload. Fixed, and existing result
  files were re-summarised from their own raw.
- **`bench/report.py` crashed** formatting those nulls, and picked whichever row
  matched a prompt length first, which could be a batch row. It now selects by
  prompt length *and* batch size, and renders missing values as `-`.
- **`bench/accuracy.py` was writing accumulated history into result files.** Its
  freshness filter identified new records by `(benchmark, model_id)`, which repeats
  on any re-run, so a repeat matched an older record, looked stale, and the script
  fell back to saving the entire server-side history. Records carry no id or
  timestamp, so the fix is positional: remember the history length before the run
  and take everything appended after it.
- **Phase E (4-bit quantisation) never ran.** Both checkpoints downloaded fine,
  then configuration died on `KeyError: 'settings'`: a model that has never been
  loaded is listed without a settings block at all, so there were no defaults to
  merge the variant patch onto. Fixed by loading once first, and `Omlx.settings()`
  now returns `{}` instead of raising. The comparison itself is still unrun.
- Of 87 attempted omlx.ai uploads, 9 succeeded and 78 failed with an internal
  server error, so most of the per-question data never left the machine. Not a
  problem here since uploads were approved, but do not rely on the upload
  succeeding as a record of a run.

---

## 9. Cache and scheduler levers are API-reachable

An earlier revision of §8 recorded the hot cache as blocked behind a hand-edited
`settings.json` and a server restart. It is not, in this oMLX build:

- `hot_cache_max_size` and `chunked_prefill` are both fields on the admin
  `GlobalSettingsRequest` (`omlx/admin/routes.py`, cache and scheduler blocks).
- `POST /admin/api/global-settings` persists them and then applies them at
  runtime. For cache fields it calls `_apply_cache_settings_runtime`, which
  updates the engine pool's scheduler config and unloads loaded models so the
  next load picks the new config up.
- Only `initial_cache_blocks`, host/port and the MCP config path are documented
  in that handler as needing a restart. `hot_cache_max_size` is not among them.

So the cost of testing the hot cache is a model reload, not a server restart or
a hand-edited config file. `Omlx.update_global_settings()` wraps it.

One asymmetry to know when verifying a change: the POST takes flat field names
while the GET returns them nested under sections, so `chunked_prefill` goes in
flat and comes back at `scheduler.chunked_prefill`, and `hot_cache_max_size`
comes back under `cache`. Reading back the name you wrote returns nothing and
looks like the write was ignored. `Omlx.global_setting(name)` searches both
levels.

Two related capabilities were found while confirming this, both of which the
earlier sessions worked around unnecessarily:

- **`POST /admin/api/cache/probe`** classifies a prompt's blocks as hot-SSD,
  disk-SSD or cold. That is a direct instrument for prefix-cache behaviour,
  where before there was only the `cached_tokens` field on a completed request.
  `bench/cache_ab.py` probes before every request.
- **Restarts are automatable if ever needed.** The server runs under the menubar
  supervisor, so `POST /admin/api/server/restart` returns 202 and the supervisor
  respawns it with about 7 s of downtime. `omlx restart` exists on PATH too. The
  endpoint is gated on `OMLX_SUPERVISED`, so it correctly refuses under a plain
  `omlx serve`.

---

## 10. Still open

Moved to **[backlog.md](backlog.md)**, which covers the whole local stack rather
than this model alone. **As of 2026-09-12 all six of the items that lived here
are closed**, and the answers are below rather than pending:

| was open here | answer | where |
|---|---|---|
| prefix-cache hit rate under a real agent loop | **86.7%** on real opencode traffic | §20 |
| the prefix audit it depended on | skills static; date and cwd roll daily, in the tail | backlog B1b |
| long-context quality above 136k | 15/15 needles and 3/3 multi-hop at 261,826 | §8 |
| 4-bit quantisation comparison | 8-bit wins both axes; build method is irrelevant | §19 |
| routing cheap calls to a small model | ~20 s per swap with a 64.7 GB partner, ~2.6 s with a 16 GB one | §18 |
| variance floor for sampling changes | **zero** — 0 of 500 flips, bit-exact at temperature 0 | §14 |

DFlash remains parked: it needs a third-party block-diffusion drafter and
promises an MTP-like single-stream win this setup already has.

backlog.md also carries the sequencing, in waves. Two items from this section were
re-ordered on dependency grounds: B2 moved early because its
characters-per-token bug is in the harness that would judge any new model's
long-context claim, and B1 was split because the cheap half can invalidate the
expensive half.

Explicitly closed, so they do not come back: ANE prefill (§3), TurboQuant KV (§5),
in-memory hot cache, `chunked_prefill`, `specprefill` (§8), raising the concurrency
limit (§8), and `qwen-code` temperature (§8).

---

## 11. Privacy note

`omlx/admin/accuracy_upload.py` uploads **every** accuracy suite result to
`https://omlx.ai/api/benchmarks/intelligence`. The payload includes a machine
`owner_hash` (derived from the IO platform UUID), hardware profile, your model
settings, and gzipped per-question results. **There is no opt-out setting.** The
only gate is `_MIN_UPLOAD_QUESTIONS = 100`: suites run with fewer than 100
samples skip the upload.

Uploads were explicitly approved for this work. To stay fully local, run
`bench/accuracy.py --samples 99` or `SAMPLES=99 bash bench/overnight.sh`.

---

## 12. Qwen3-Coder-Next re-baseline (backlog A1)

`mlx-community/Qwen3-Coder-Next-6bit`, 64.7 GB on the Hub and 60 GB on disk. 80B
total parameters, ~3B active, 512 experts with 10 routed, hybrid Gated DeltaNet
plus Gated Attention, `model_type: qwen3_next`, supported by the mlx_lm 0.31.3
that oMLX bundles. Build classification per §A2a: 6-bit RTN with the converter's
formulaic 8-bit bump on the 96 MoE router gates, and the mlx-community,
lmstudio-community and NexVeridian builds are byte-identical.

### It wins on speed without any speculative decoding

`results/tp_codernext_6bit.json` against `results/tp_baseline.json` (27B, no
accelerators) and `results/tp_mtp_full.json` (27B as shipped, MTP on).

| prompt | 27B plain | 27B shipped | Coder-Next | vs plain | vs shipped | CN prefill t/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1,024 | 18.2 | 36.4 | **78.5** | 4.3x | 2.2x | 1,619 |
| 4,096 | 18.0 | 30.2 | **76.0** | 4.2x | 2.5x | 2,520 |
| 16,384 | 17.3 | 33.7 | **71.4** | 4.1x | 2.1x | 2,475 |
| 65,536 | 15.7 | 25.8 | **57.7** | 3.7x | 2.2x | 1,598 |
| 131,072 | - | 22.6 | **45.8** | - | 2.0x | 999 |
| 200,000 | - | - | **36.0** | - | - | 736 |

Decode is 2.0-2.5x the *fully accelerated* shipped setup and about 4x the
unaccelerated 27B, which is the fair architectural comparison. The mechanism is
the one §A of the backlog predicted: decode is memory-bandwidth-bound, and this
model reads ~3B active parameters per token instead of 27B.

Note the last row. Coder-Next at a 200,000-token prompt still decodes faster
(36.0 t/s) than the shipped 27B does at 16k (33.7 t/s).

**Prefill is the larger win and the one that matters most here.** Against the 27B's
686 t/s at 16k, 539 at 65k and 387 at 131k, Coder-Next runs 2,475 / 1,598 / 999 —
3.6x, 3.0x and 2.6x. §8 established that this workload is prefill-bound under
concurrency and that agentic loops pay cold prefill repeatedly, so this is worth
more than the decode number.

### There is no MTP path for this model, and that is now settled

The 1.97x decode win in §4 came from a separate `Qwen3.8-27B-MTP-8bit` drafter,
not from anything in the base checkpoint, so it was never going to transfer for
free. Three checks, all negative:

- the 6-bit build's `config.json` has no `nextn`/`mtp` keys;
- its `model.safetensors.index.json` holds 1,891 tensors and **zero** matching
  `mtp` or `nextn`;
- the upstream `Qwen/Qwen3-Coder-Next` config has no MTP block either, and a Hub
  search returns no MTP drafter for it.

So every number above is unaccelerated. Any future drafter is upside, not a
prerequisite. `specprefill` was predicted in §8 to need a sparse checkpoint and is
now worth its one re-test here; it has not been run yet.

### Long-context quality matches the 27B and costs less

`results/longctx_codernext.json`, same harness and seeds as §8's rerun.

| target | verified prompt tokens | needles | multi-hop | cold prefill | vs 27B |
| --- | --- | --- | --- | --- | --- |
| 65,536 | 65,221 | 5/5 | pass | 38.7 s | 3.1x faster |
| 131,072 | 130,755 | 5/5 | pass | 126.1 s | 2.8x faster |
| 262,144 | 261,813 | 5/5 | pass | 468.4 s | 2.4x faster |

15/15 and 3/3, no depth penalty, at the full window — identical quality to the 27B
at 2.4-3.1x the speed. Repeat questions at 262k came back in 7.5-16.1 s against
the 27B's 15.5-19.2 s, at the same 99% cache reuse.

This also validated B2's redesign: the harness re-fitted itself to a different
tokenizer with no code change, landing on 261,813 tokens against a 261,824 target.
The fitted intercept moved from 1,286 to 1,036, which is exactly the term a
hardcoded characters-per-token constant would have got wrong.

### Memory, and what it means for 6-bit versus 8-bit

Peak resident, from the throughput runs:

| prompt | peak GB |
| --- | --- |
| 1,024 | 61.6 |
| 131,072 | 73.3 |
| 200,000 | 79.2 |

That is ~88 KB per token of KV growth, linear, extrapolating to **~85 GB at the
full 262k**. Far cheaper per token than the 27B, whose Gated DeltaNet layers this
model has more of: during §8's 262k run the 27B server was sampled at 72 GB
against a 29.5 GB checkpoint, so ~40 GB of KV where this needs ~23 GB.

The consequence for the open 6-bit/8-bit question: 8-bit is 84.7 GB against 6-bit's
64.7 GB, so an 8-bit build at full context lands near **105 GB of 128**. Feasible,
but it leaves ~23 GB of headroom and forecloses keeping any second model resident —
which is what backlog A3 and E4 both need. 6-bit at ~85 GB leaves ~43 GB.

### Behaviour

Tool calls work in the standard OpenAI shape: `finish_reason: tool_calls`, correct
function name, and arguments that parse as JSON including optional parameters.
This was the flagged risk — Coder-Next has its own native function-call format —
and oMLX normalises it. Verifying the same through a LiteLLM hop remains open
(backlog C4). Code generation and exact instruction-following both behave.

### What is not measured yet

**Quality on hard tasks.** Everything above is speed, memory, retrieval and
format. No accuracy suite has been run against this checkpoint, so the claim
"better at this workload" is established on every axis except the one the whole
exercise is about. That is the remaining gate, and §8's sizing applies: judge it
with `bench/paired_compare.py` on per-question data, not on 500-sample suite
scores that cannot resolve under ~2 points.

---

## 13. Quality: Coder-Next loses, and the quantisation run says something else

§12 measured Coder-Next on speed, memory, retrieval and tool format and it won
every one. This is the axis that was missing, and it reverses the conclusion.

### The accuracy pass

500 samples per suite, batch 8, thinking off, deterministic sampling — identical
settings to `acc_ship_*`, because a different sample count or batch size would
have made the pair uncomparable. p-values are exact two-sided McNemar on the
paired per-question verdicts (`bench/paired_compare.py`), which is the only
instrument with the power to read differences this size.

| suite | 27B 8-bit | Coder-Next 6-bit | delta | flips A/B | p |
| --- | --- | --- | --- | --- | --- |
| humaneval | 93.9 | 90.2 | -3.7 | 9 / 3 | 0.146 |
| mbpp | 80.4 | 80.2 | -0.2 | 34 / 33 | 1.0 |
| **livecodebench** | **59.8** | **43.2** | **-16.6** | **95 / 12** | **0.0** |
| mmlu_pro | 64.0 | 58.0 | -6.0 | 74 / 44 | 0.0073 |
| gsm8k | 93.6 | 93.8 | +0.2 | 18 / 19 | 1.0 |
| mathqa | 43.8 | 46.8 | +3.0 | 62 / 77 | 0.235 |
| mmlu | 80.0 | 83.2 | +3.2 | 27 / 43 | 0.072 |
| arc_challenge | 95.0 | 93.6 | -1.4 | 18 / 11 | 0.265 |
| hellaswag | 93.6 | 89.2 | -4.4 | 37 / 15 | 0.0032 |
| winogrande | 80.2 | 76.6 | -3.6 | 50 / 32 | 0.060 |
| truthfulqa | 85.6 | 87.0 | +1.4 | 23 / 30 | 0.410 |
| safetybench | 86.2 | 80.8 | -5.4 | 44 / 17 | 0.00073 |
| bbq | 94.8 | 94.2 | -0.6 | 22 / 19 | 0.755 |

Pooled: code p = 0.00000 (27B better), reason p = 0.448 (no difference), general
p = 0.174 (no difference), safety p = 0.0039 (27B better).

**livecodebench carries the whole result**, and it is not subtle: 95 questions the
27B answered and Coder-Next did not, against 12 the other way. humaneval and mbpp
show nothing. The split is informative in itself — those two are function
completion, livecodebench is competitive programming against stdin/stdout.

**§14 explains where this gap lives without excusing it.** Most of it is failure
to produce a runnable, contract-conforming program rather than wrong algorithms —
but that failure survives being told the contract explicitly, so the -16.6 stands
as a real deficit. Read §14 before acting on this table.

### Three attempts to kill the livecodebench result

An 8:1 flip asymmetry is the shape of a systematic failure, not a gradual quality
gap, so it was worth trying to explain away. None of these did:

- **Storage truncation.** `question_results.predicted` is cut to 200 characters,
  but uniformly: 470 of 500 for the 27B, 475 of 500 for Coder-Next. Grading
  happened server-side on the full text.
- **Output format.** Failures do not cluster in one answer shape. Coder-Next fails
  more in every bucket — bare function 85% vs 53%, import-first 61% vs 42%,
  top-level 27% vs 14%.
- **Generation truncation.** Re-running a failed question directly gave a complete
  answer, `finish_reason: stop`, 150 tokens, nowhere near a cap.

**What did not resolve at the time:** that same re-run produced a *correct*
solution, hand-traced against the worked example, for a question the suite marked
wrong. That single thread, pulled in §14, unwound most of this section's
headline.

### The quantisation run, which lands the other way

`bench/quant_compare.py` ran for the first time (FINDINGS §10.3 had it fixed but
unrun). 27B 4-bit RTN against the shipped 8-bit, same suites and settings:

| | code pooled | reason pooled |
| --- | --- | --- |
| verdict | no difference, p = 0.130 | **8-bit better, p = 0.0028** |

Per suite, 4-bit costs -1.8 humaneval, -0.6 mbpp, **-2.4 livecodebench (p = 0.224,
not significant)**, and -4.2 mmlu_pro (p = 0.0055), -1.8 gsm8k (p = 0.049).

So **dropping the 27B to 4-bit costs reasoning but not coding**, and it is 1.4x
faster at 15.5 GB against 29.5.

### What the three arms say together

| | decode @16k | livecodebench | mmlu_pro | peak GB @65k |
| --- | --- | --- | --- | --- |
| 27B 8-bit | 33.7 | **59.8** | **64.0** | 44.5 |
| 27B 4-bit | 49.1 | 57.4 | 59.8 | 29.9 |
| Coder-Next 6-bit | **71.4** | 43.2 | 58.0 | 67.7 |

Coder-Next is twice the speed at materially lower end-to-end coding accuracy; §14
locates the deficit precisely rather than reducing it. The working notes called
dense-vs-MoE "the biggest single gap in the current setup" and it is, for
throughput. On quality it is mildly negative on code and clearly negative on
multi-domain reasoning, where mmlu_pro's -6.0 (p=0.007) survives §14 untouched
because that suite has no I/O contract to fail.

The option the data actually supports was not on the original list: **the 27B at
4-bit as a coding model**, 1.4x faster and 15 GB smaller with no measurable code
cost, with 8-bit retained for reasoning. Both fit resident together in 45 GB.

This also promotes best-of-N (backlog D2) from a curiosity to the central
question. Coder-Next's speed is only worth something if it can be converted back
into quality against a verifier, and that is now the cheapest untested route to
the quality ceiling.

---

## 14. What the variability check found, and why §13 needed correcting

Two questions were outstanding: how much of the measured difference is run-to-run
noise, and whether livecodebench measures what its score implies.

### The harness is exactly reproducible, so none of it is noise

`bench/accuracy.py reason --suites mathqa --samples 500` re-run against the same
model, same settings, compared to the original arm:

| | |
| --- | --- |
| score | 43.8% both runs |
| discordant questions | **0 of 500** |

Zero flips. Not "within chance" — identical, question for question. The engine is
bit-exact too: six identical requests at temperature 0 produced six identical
SHA-256 hashes.

Three consequences. Every cross-model flip in §13 is genuine model difference, so
the McNemar p-values stand as computed. The variance floor that backlog B3 was
parked against does not exist at these settings, so B3 can be closed rather than
merely parked. And **re-running a suite to confirm a result is pointless here** —
it would return the same numbers by construction. The planned 3.5-hour
livecodebench re-run was cancelled on this basis.

### livecodebench mostly measures I/O-contract compliance

The suite does not grade reasoning about code. `omlx/eval/livecodebench.py`
extracts the last fenced block from the response, writes it to a temp file, runs
it under `python3` with a 30 s timeout and a 256 MB cap, and compares stdout
exactly against the first three public test cases. A model loses the point for
writing a function instead of a script, for guessing the input serialisation
wrong, for printing `true` where the case wants `True`, or for being slow.

The prompt hands over a LeetCode-style description — *"Return the maximum
distance"* — with an instruction to read stdin and write stdout, and **never
states how the inputs are serialised**. Question 2857's test input is `'5\n10'`,
two values on separate lines. Coder-Next wrote `map(int, input().split())`, which
reads one line, and died on the unpack. The algorithm was right; the guess was
not.

`bench/lcb_audit.py` replays that extraction and execution over the stored
generations and sorts every failure into a bucket. It needs no GPU: oMLX truncates
`predicted` to 200 characters but keeps the full text in `raw_response`.

| bucket | 27B | Coder-Next |
| --- | --- | --- |
| **wrong_output** (ran, produced an answer, answer wrong) | **79** | **71** |
| crash_ValueError (`invalid literal for int()`) | 85 | 137 |
| no_output (ran, printed nothing) | 8 | 44 |
| stdin unpack / EOF | 1 | 7 |
| IndentationError / SyntaxError | 2 | 6 |
| case_mismatch | 0 | 3 |
| IndexError / NameError / TypeError / UnboundLocal | 22 | 8 |
| timeout | 3 | 4 |
| total failures | 201 | 284 |

**Coder-Next produces fewer genuinely wrong answers than the 27B, 71 against 79.**
The entire 83-failure gap is I/O: 201 I/O-shaped failures against 97.

Scoring only the attempts that ran and printed something:

| | raw | conditional on running |
| --- | --- | --- |
| 27B 8-bit | 59.8% | 79.1% |
| Coder-Next 6-bit | 43.2% | 75.3% |
| gap | **-16.6** | **-3.8** |

That -3.8 is the number to believe, and it is corroborated by the two coding
suites with no I/O contract at all: humaneval -3.7 and mbpp -0.2. Three
independent measurements agree on a 0–4 point coding deficit. The 16.6 was a
benchmark artifact.

**Stated honestly:** conditioning on "the code ran" conditions on an outcome the
model partly controls, so this is a decomposition, not an unbiased estimate.

### The obvious implication, tested, and false

The decomposition above suggested the failures were cheap: if the suite never
states its input serialisation, then stating it should recover most of them. That
is a testable claim and `bench/lcb_io_fix.py` tested it. Sixty of Coder-Next's
I/O-shaped failures were regenerated with a system prompt that spells out the
contract — read all input from stdin robustly, the program must run and print,
print only the answer, match boolean capitalisation, one code block — then
extracted and executed through the identical path.

**2 of 60 recovered. 3%.** The failures came back in the same buckets: 42
`crash_ValueError`, 8 `no_output`. Projected across all 200 I/O-shaped failures in
the suite, the score moves 0.432 to 0.445 against the 27B's 0.598.

A first attempt at this test capped generation at 4,096 tokens where the suite
uses 16,384, which truncated long answers into `no_output` and would have
overstated the failure. Re-run at the correct cap, `no_output` fell from 16 to 8
and `ValueError` rose from 37 to 42; the recovery rate barely moved. Seven of the
sixty hit even the 16,384 cap, so Coder-Next writes very long answers on hard
problems — a real cost of its own.

### So §13's headline was right and this section's first draft was wrong

The taxonomy stands: Coder-Next's failures really are dominated by crashes rather
than wrong answers, and it really does produce fewer wrong answers than the 27B,
71 against 79. What does not stand is the inference drawn from it. These are not
convention mistakes a clearer prompt fixes. They reproduce under explicit
instruction, deterministically, in the same buckets.

The honest characterisation is narrower and worse for Coder-Next: **it is roughly
as good at writing a correct function body and substantially worse at producing a
complete, runnable program that honours an I/O contract.** humaneval (-3.7) and
mbpp (-0.2) ask for the former and show almost nothing. livecodebench asks for the
latter and shows -16.6. That gap is real, not a scoring artifact.

For agentic coding this is the wrong weakness to have. Producing complete runnable
artifacts is the job, not a benchmark conceit.

### What the lineup becomes

Coder-Next is 2.0-2.5x the decode speed and 2.6-3.6x the prefill, at a real cost
in end-to-end program correctness and a clear deficit in multi-domain reasoning
(mmlu_pro -6.0, p=0.007, with no I/O contract to blame, as with hellaswag -4.4 and
safetybench -5.4).

It is therefore a latency instrument, not a quality one: worth using where a
verifier checks the output, where the task is bounded edits rather than
whole-program generation, or where 262k of cheap context is the point. The 27B
stays the default for anything whose correctness is not independently checked.

### The lesson worth keeping

Three conclusions in one day, each overturning the last: the score said
Coder-Next was far worse; the taxonomy said the score was an artifact; the
remediation test said the taxonomy's explanation was wrong. Only the last was a
prediction that could fail. Decomposing a result explains where it comes from but
cannot tell you what it means — for that the explanation has to be turned into a
claim about what should happen next, and then checked.

---

## 15. Best-of-N converts the speed into quality, where a verifier exists — SUPERSEDED BY §17

> **This section's conclusion was reversed by measurement on 2026-09-12.** Run
> head to head against the alternative it was supposed to beat, best-of-4
> recovered **2 of 12** problems where the 27B alone recovered **6 of 12**, in
> the same wall-clock. The error was not in the numbers below but in what they
> were compared against: every figure here is a model against *itself* at a
> different N, which is not the decision anyone faces. See §17.
>
> Kept in full because the reasoning is sound given what was measured, and
> because the way it failed is the useful part.

Backlog D2, and after §14 the only route left by which Coder-Next's speed could
buy back its accuracy. The working notes claimed continuous batching makes
best-of-N nearly free; §8 measured the opposite, 1.38x aggregate throughput for
4.9x p95 latency at 8 concurrent requests. Neither settled it, because §8's test
sent *different* prompts and was prefill-bound, where best-of-N sends one prompt N
times — the batching best case.

### Cost: N=4 costs 1.6x the wall-clock, not 4x

`bench/best_of_n.py --cost`, one identical prompt fanned out N ways, measuring
wall-clock to *all* N complete. Aggregate tokens/sec is the wrong statistic here:
nobody waits for the average, they wait for the last stream to finish.

| N | wall to all-N | vs N=1 | aggregate | per stream |
| --- | --- | --- | --- | --- |
| 1 | 5.16 s | 1.00x | 63.2 t/s | 63.2 |
| 2 | 5.90 s | **1.14x** | 115.7 t/s | 57.9 |
| 4 | 8.24 s | **1.60x** | 171.3 t/s | 42.8 |
| 8 | 13.29 s | 2.58x | 228.3 t/s | 28.5 |

§8 was right about its own workload and wrong as a general claim. Four candidates
cost 1.6x the time of one.

### Value: pass@4 recovers 22% of the failures

`bench/best_of_n.py --value`, on 40 livecodebench problems Coder-Next got wrong,
sampled at temperature 0.7 and verified through the same execute-and-compare path
the suite uses.

| | |
| --- | --- |
| greedy re-check | **1 of 40** |
| pass@4 | **9 of 40 (22%)** |
| median wall per problem at N=4 | 28.2 s |

The greedy re-check matters: re-running the same problems greedily recovered
almost nothing, which independently confirms the suite's verdicts and rules out
the chat-path discrepancy §14 flagged as an explanation for the deficit. The gain
is from sampling diversity, not from a different code path.

### What that does to the lineup

Projecting 22% recovery across all 284 failures:

| | livecodebench | effective decode at 16k |
| --- | --- | --- |
| 27B 8-bit, greedy | 59.8% | 33.7 t/s |
| Coder-Next, greedy | 43.2% | 71.4 t/s |
| **Coder-Next, best-of-4** | **~56.0%** | **44.6 t/s** |

Best-of-4 closes the 16.6-point gap to **3.8 points** while still running **1.32x
faster than the 27B does at N=1**. The speed is convertible after all — §14's
conclusion that Coder-Next is "a latency instrument, not a quality one" holds only
at N=1.

**The precondition is a verifier, and it is not optional.** livecodebench supplies
one by executing the code. Best-of-N is worth nothing without something that can
reject bad candidates: in real work that means tests, a compiler, a type checker
or a renderer. Where those exist — which is most of this setup's coding and all of
its diagram work — Coder-Next plus best-of-4 dominates the 27B on both axes. Where
they do not, §14 stands and the 27B remains the default.

This also revives the diagram lane (backlog E) on a stronger footing than it had.
Its whole premise was a deterministic verifier, and best-of-N is a way to exploit
one that needs no fine-tuning at all.

### Prefix-cache audit (backlog B1b)

The cheap half of B1: check whether the shared prefixes opencode sends are
byte-identical across calls, since one nondeterministic field silently converts a
cache hit into a full prefill.

- **Skills are static.** Nine `SKILL.md` files under `~/.agents/skills`, no
  runtime interpolation; `{{.MARP}}` in ey-marp is documentation, not a template
  evaluated at send time.
- **The injected environment block carries a date.** opencode prepends working
  directory, platform and *today's date* to the system prompt. The date changes
  the prefix once per day and the working directory changes it per project.
  Neither is per-request, so within a session the prefix is stable.
- **Placement limits the damage.** The environment block sits after the bulk of
  the static instructions, so a date rollover invalidates the tail rather than
  the whole prefix.
- **One open risk:** the available-skills list is injected after the environment
  block and is assembled from two directories. If that enumeration is not sorted
  deterministically it would reorder between sessions, which is exactly the
  silent cache-buster the working notes warned about. Not confirmed either way
  here; it needs `POST /admin/api/cache/probe` against a live session (B1a).

### Client wiring, and the trap in reading §15 too eagerly

`~/.config/opencode/opencode.json` (symlinked into the dotfiles repo) now carries
all seven model ids, and five agents moved to Coder-Next: `title`, `summary`,
`compaction`, `explore`, `general`, plus `small_model`. `build`, `plan`, `speckit`
and `speckit-wide` stay on the 27B.

The reasoning for that split is the thing worth recording, because §15 invites the
opposite conclusion. **opencode never does best-of-N** — every call is N=1, and at
N=1 §14 applies rather than §15. So Coder-Next takes the work that is
speed-dominated and quality-insensitive, and the 27B keeps everything whose
correctness nothing else checks. Moving `build` would have bought 2x decode on the
main edit loop at exactly the weakness §14 identified.

Two details the model entries have to get right: Coder-Next is
`Qwen3NextForCausalLM`, text only, so `attachment` is false and `modalities.input`
is `["text"]` — the 27B is a VLM and declares image input, and copying its entry
across would advertise a modality this checkpoint does not have. `reasoning` is
false for the same reason there is no `cn-reason` profile.

Residency was already correct and needed no change: the 27B reports
`is_pinned: true` and Coder-Next does not, so Coder-Next is the one that pages out
under pressure — which is the right way round, since the 27B is the quality
default and carries the four profiles everything else depends on.

Verified end to end: `opencode models omlx` lists all seven, and `opencode run
--agent explore` completed a real tool-calling task on `cn-agent` in 21.6 s.


---

## 16. The routing layer, and three things it does not do

LiteLLM behind Postgres, pinned **by digest** rather than tag — a tag can be
repointed at a new image, which is what the 1.82.x malware advisory actually
describes. One virtual key scoped to a `local` access group; a call to anything
outside it is refused 403 before reaching any router, which pre-verifies the
guardrail the cloud work will need.

**Overhead is +21.1 ms median** (direct 295.3 ms, proxy 316.4 ms, 9 interleaved
repeats at `max_tokens=1` so the hop is not drowned by decode). Reported as a
fixed delta rather than a ratio, because a ratio taken on a 1 s request says
nothing about a 20 min one. It is 0.167% of a 16k cold prefill and **2.1% of a
1 s request** — so long-prompt work can move behind the proxy and short-prompt
throughput measurement cannot. One request in nine cost +373 ms rather than
+21 ms, almost certainly the spend-log flush.

Three things that do not work the way the plan assumed:

**`max_budget` does not enforce for local models, even with Postgres.** The
database is necessary and not sufficient: local deployments carry no per-token
pricing, so `spend` stays exactly 0.0 against a 5.0 cap no matter how much
traffic runs. Token counts *are* logged per request, so usage tracking works;
only the budget mechanism is dormant, and it stays dormant until real pricing
arrives with a cloud provider.

**`context_window_fallbacks` is reactive, not proactive.** It fires only when
the backend raises a context-window error. `max_input_tokens` in `model_info` is
otherwise inert metadata that the router never pre-checks: a 4,059-token request
against a deployment declaring 2,048 was served anyway, no fallback, no log line.
The fix is `router_settings.enable_pre_call_checks: true`, after which the same
request routed correctly. Found by shrinking the declared window rather than by
paying a real 131k prefill — the mechanism is identical and the cost is 1/50th.

**The corporate TLS proxy was a non-event.** The root CA was already extracted and `docker pull`
works through the inspection proxy untouched. The CA is mounted into the
container's trust store but is **inert**: nothing in a local-only configuration
makes an outbound TLS call, since oMLX is plain HTTP on the host. Do not record
it as verified until a cloud provider exercises it.

Tool calls survive the hop intact, including Coder-Next's own function-call
format, verified both as a single graded call and as a full `opencode run` task
with file edits.

---

## 17. Best-of-N does not work here, and §15 says why it looked like it did

§15 concluded that sampling N against a verifier converts Coder-Next's speed
into quality. Measured directly, it does not.

**The instrument was wrong, not the arithmetic.** Every cost figure in §15 — and
the 1.75x / 2.40x / 4.84x figures produced while building the gate — compares a
model against *itself* at a different N. Nobody faces that decision. The decision
is between two things a request could be sent to, so both were run head to head
on 12 livecodebench problems the sampler had actually failed, same verifier, same
warm ~3.4k shared prefix:

| arm | recovered | wall-clock | correct answers/min |
|---|---|---|---|
| Coder-Next best-of-4 + verifier | **2/12** | 368.8 s | 0.33 |
| 27B 8-bit greedy, N=1 | **6/12** | 390.9 s | **0.92** |

Three times the correct answers in the same wall-clock. §15 projected best-of-4
landing 1.32x faster at ~56.0 against 59.8; the measured reality is *the same
speed and a third of the answers*.

**Why it fails, mechanically: best-of-N and MTP compete for the same silicon.**
The speculative-decoding win that makes the sampler fast is single-stream only —
1.74x at batch 1, 0.99x at batch 2+ (§8) — so sampling N destroys the very
advantage that was supposed to pay for the extra samples. Measured directly,
per-stream decode collapses **63 → 26 tok/s** from N=1 to N=4 while aggregate
throughput rises only 1.67x. On hardware without speculative decoding the trade
would look completely different. **This is a property of this setup, not of
best-of-N.**

Two further mechanisms worth keeping, both found while costing it:

- **Prefix sharing inside one burst is partial and racy.** N=4 cold on a 6k
  prefix returned `cached=[0, 4096, 0, 4096]` — two of four raced to prefill the
  same blocks and duplicated the work. §15's "a shared prompt is the batching
  best case" holds *across* calls, not *within* one.
- **The straggler dominates.** Wall-to-all-complete is set by the slowest
  candidate; at temperature 0.7 output length varies enough that free-running
  generation cost 4.84x where an equal token budget cost 2.40x. Verifying
  candidates as they arrive and returning on the first pass recovers part of
  that, but cuts time-to-answer only — abandoned candidates keep decoding
  server-side, so the machine still pays for N.

**What survives.** `bench/verifier.py` — the runner, with `ok` and `ran` kept
separate so "verifier rejected it" and "verifier never ran" can never be
confused. What is closed is *sampling N to pick a winner*, not *verification*.
Re-open only if the lineup loses MTP, or if a verifier appears whose pass@N
recovery is far above livecodebench's 22%.

---

## 18. The prefill memory guard, and two retractions

This section was written wrong twice before it was written right. Both wrong
readings are recorded, because both were plausible and one is the obvious guess.

**What the guard actually projects.** For a 27B request with a single model
resident, the KV+SDPA projection is linear in prompt length:

| prompt | projection |
|---|---|
| 4,000 tok | 0.599 GB |
| 32,000 tok | 1.870 GB |
| 128,000 tok | 6.210 GB |

Slopes of 45.4 and 45.2 KB/token — so **~45 KB/token plus ~0.42 GB fixed**. It
is neither a fixed arena nor sized to the configured context.

**Retraction 1: "KV is sized to the configured context."** Inferred from a 43 GB
figure seen against an 8k prompt on a 131k profile, and it predicted `qwen-long`
could no longer reach its verified ceiling. **Tested and false** — a ~240,000
token prompt was accepted and completed in 907 s.

**Retraction 2: "the guard over-estimates KV by ~9x."** Also wrong, and in the
opposite direction. The per-request projection above is *lower* than the ~129
KB/token of host memory growth measured during prefill. Those measure different
things — host growth includes allocator slack and more than the KV tensor — but
there is no 9x over-estimate to fix. **The 42–43 GB figures that started all this
were observed only during concurrent load/eviction transitions and remain
unexplained.** They are real and reproducible in that condition and do not
describe steady-state behaviour.

**The real constraint is residency, and it is simple arithmetic.** Under the
balanced tier the ceiling is 102.14 GB:

| | GB |
|---|---|
| 27B weights + Coder-Next weights | 96.24 (oMLX's own figure) |
| headroom left for KV | **5.90** |
| 27B weights + oQ4e weights | 44.2 |
| headroom left for KV | **57.9** |

With Coder-Next as the partner there is no room for a second model's KV, so any
substantial request evicts it — measured at **~20–21 s per alternation, on every
alternation**, with an outright `prefill_memory_exceeded` refusal for requests
landing mid-transition. With oQ4e the same alternation runs at **2.6 s with zero
evictions**. That is the whole of §19's practical case.

**Guard configuration, now established.** Tier accepts exactly `aggressive`,
`balanced` and `custom`. `memory_guard_custom_ceiling_gb` **does take effect at
runtime** — an earlier note calling it inert was wrong; it is simply *ignored
unless the tier is `custom`*, and setting `custom` without a positive ceiling is
rejected outright. Model loading is checked separately from prefill, against
`current + model size`. None of these levers were needed once the lineup fell to
44 GB, and they are the first thing to reach for if a third model is ever added.

---

## 19. The lineup: 8-bit for quality, oQ4e for speed

**Build method does not rival bit count.** The one genuine data-driven mixed-up
4-bit build on the Hub performs the same as stock RTN 4-bit — p = 0.582
reasoning, p = 0.096 code — and both lose to the shipped 8-bit:

| comparison | reasoning | code |
|---|---|---|
| oQ4e vs RTN 4-bit | p = 0.582, no difference | p = 0.096, no difference |
| oQ4e vs 8-bit | **8-bit better, p = 0.0095** | **8-bit better, p = 0.00119** |

That closes the quantisation lane barring a DWQ checkpoint, which is a different
procedure and does not exist for either model. It also **fails to replicate §13's
one encouraging result**: RTN 4-bit matched the 8-bit on code at p = 0.130, oQ4e
does not (livecodebench 59.8 → 54.0, p = 0.00193). "4-bit is safe for code" was
the more favourable of two samples, not a fact.

**But oQ4e replaces Coder-Next**, which is where its value turned out to be:

| oQ4e vs Coder-Next | |
|---|---|
| code | **oQ4e better, p = 0.00006** — livecodebench **43.2 → 54.0** |
| reasoning | no difference, p = 0.383 |
| weights | **16.0 GB** vs 64.7 |
| residency with the 8-bit | **no eviction, 2.6 s swaps** vs eviction every time, ~20 s |
| decode @16k | 58.8 vs 71.4 tok/s |
| prefill @16k | 798 vs 2,475 tok/s — **Coder-Next 3.10x** |

Coder-Next keeps one durable advantage, 3.1x prefill from its hybrid attention.
It does not survive the arithmetic: at 16k that saves 13.9 s per call against a
~20 s alternation charge, break-even at ~1.4 prefills per alternation, on a
routing table that alternates on almost every call. It was losing before quality
was counted.

Note oQ4e has **no prefill advantage over the 8-bit** — 798 vs 793 tok/s, same
architecture. Fewer bits buys decode (1.73x) and memory, not prefill. Its
in-checkpoint MTP is also better-behaved than the 8-bit's: `mtp_compatible=true`
with no sidecar drafter needed, measured 2.12x against the 8-bit's externally
drafted 1.97x.

---

## 20. Prefix-cache hit rate under a real agent loop: 86.7%

§10 ranked this the highest-value unmeasured lever. Measured on a real `opencode`
task — glob, read, edit — across 5 requests averaging 7,088 prompt tokens:
**30,720 of 35,440 tokens reused**.

That 30,720 is exactly **15 × 2,048**, and the coincidence is the finding: **the
cache works in whole 2,048-token blocks**. A 4,523-token prompt reuses exactly
4,096 on repeat; a 22-token prompt reuses **zero, always, however often it is
sent**. So the achievable hit rate is bounded by
`floor(tokens/2048)*2048/tokens`, and short calls are not slow to cache, they are
structurally uncacheable.

The practical answer is therefore favourable: agentic loops are **not** paying
cold prefill repeatedly, because at ~7k tokens a request clears three blocks
comfortably. The date and cwd that opencode injects roll over daily but sit in
the tail, where they invalidate at most one block.

Measure it with `bench/cache_probe.py`, which reports the **delta** between two
marks. The cumulative `cache_efficiency` on `/admin/api/stats` is not usable on
its own — it read 81.4% over 729 requests on a server that had served ~40 h of
pathologically repetitive benchmark traffic.

---

## 21. Task-shaped metrics, and the three ways they mislead

`bench/taskbench.py` scores what is actually wanted from these models against
deterministic verifiers rather than a judge: PlantUML renders, draw.io XML has a
real `mxGraphModel`, Python behaves as asserted, tool calls are usable. It never
touches the accuracy queue, so §11's upload does not apply.

**The first version measured nothing.** Sixteen tasks, both tiers scored 16/16,
and the tool correctly reported "no significant difference" — a statement about
the tasks, not the models. A task set everything passes is exactly as
uninformative as one nothing passes. Difficulty is now verified by writing a
reference answer for every hard task rather than assumed.

Three traps, each of which produced a confident wrong answer first:

**Temperature confound.** Comparing role aliases `coder` (temp 0.7) against
`fast` (temp 0.3) showed the **4-bit model winning 27/27 to 24/27**. That is
sampling, not capability: `force_sampling` means the profile's temperature
applies and cannot be overridden per request, so comparing aliases compares
*profiles*. Like-for-like at 0.7 the direction reverses to **98% vs 91%**.
Compare profiles when choosing a profile; compare equal sampling when choosing a
model.

**Network-dependent verdicts.** A model emitting
`!include https://raw.githubusercontent.com/...` makes the verdict depend on
GitHub; one task failed on a **404** with perfectly good diagram source. Those
are now inconclusive rather than failures.

**The locally installed PlantUML rejects `par ... and ... end`** (1.2026.7, exit
200) while accepting `par ... end`, `group`, `opt` and `break`. Textbook-correct
source that will not render on this machine — worth knowing before trusting any
PlantUML output here.

**Capability and reliability are reported separately** because they disagree:
8-bit and oQ4e are identical on "passed at least once" (27/27 vs 26/27) and
**98% vs 91%** per attempt. And the harness prints its own power limit — 27 tasks
resolve differences of roughly 15 points and up, so that 7-point gap is
**unmeasured, not absent**. Removing the upload and the suite-score blindness
does not manufacture statistical power.

---

## 22. Parameter count is not the lever on 128 GB — the GGUF probe, closed

Backlog B5 and A4. The question was whether a much larger model at lower
precision beats the shipped dense 27B, and whether that justifies maintaining a
second serving stack. Both answers are no.

**The probe as specified could not run, and would have confirmed its own
premise.** DeepSeek V4-Flash at IQ2 is 110–125 GB against a 107.52 GB Metal cap,
exceeded before any KV; fitting it means raising `iogpu.wired_limit_mb` to ~120
and leaving macOS ~8 GB, which §H already documents as thrashing and kernel-panic
territory. And at 284B, *anything* that fits is ~2.5 bits/param — the degraded
regime the rule already predicts loses.

**There is no larger Qwen3.8 to substitute.** The family is 27B dense plus 2B/4B/9B
distills. `Qwen3.8-Flash-Next` is 180B but its architecture is
`Qwen4ExpForConditionalGeneration` (`model_type: qwen4_exp`) — a different
architecture, not a scaled-up Qwen3.8. So **every candidate confounds size with
generation or architecture**; there was no clean version of this experiment
available.

`unsloth/Qwen3.5-122B-A10B` was chosen as the least-bad: 10B active sits between
Coder-Next's 3B and the 27B's dense, both quants clear the degraded regime, and
it is an Unsloth dynamic quant — the one thing B5 named as a reason to build the
lane at all. Served by llama.cpp; the same 150 livecodebench questions the
shipped 8-bit answered, replayed and graded through the same extract-and-execute
path (`bench/gguf_probe.py`).

| | livecodebench (150q) | vs 27B | p |
|---|---|---|---|
| **Qwen3.8-27B-8bit** (shipped) | **63.3%** | — | — |
| Qwen3.5-122B Q5_K_S, 86.4 GB | 56.7% | −6.7 | 0.087 |
| Qwen3.5-122B Q4_K_M, 76.5 GB | 55.3% | −8.0 | **0.043** |

**The extra bit bought nothing**, and that is the load-bearing part: Q5 against
Q4 is p = 0.790, +1.3 points, 6 flips each way. Precision was therefore *not* the
limiting factor — at 4 bits the model was already expressing what it has — so the
size result cannot be dismissed as quantisation damage.

**Three independent measurements now converge:**

| | delta vs the dense 27B |
|---|---|
| 80B MoE, 6-bit (Coder-Next, §13) | −16.6 |
| 122B MoE, 4–5 bit (here) | −6.7 to −8.0 |
| same model at 4-bit vs 8-bit (§19) | worse on both axes |

Parameter count is not the lever on this machine. **B5 closes with it:** nothing
in the GGUF lane justified a second model store, and llama.cpp was uninstalled
after the run.

### Three things worth keeping beyond the verdict

**Thermal drift is real, and it is ours too.** Per-question time climbed
**12.1 → 22.3 s within a single run**, ~45% degradation over ~50 minutes. This
independently reproduces a third-party M5 Max measurement of −23% over 3 minutes
of sustained decode. Interleaved A/Bs are unaffected — drift hits both arms — but
**any absolute throughput figure taken late in a long run is understated**, which
includes the tail of every multi-hour accuracy suite in this document.

**105.9 GB of a 107.52 GB cap, with 3.5 GB of swap in use.** Q5_K_S completed,
but that is the edge of what this machine does. Reducing llama.cpp's slots from
4 to 1 recovered only 0.6 GB — KV is small beside an 86 GB model, so there is no
configuration trick that makes something bigger fit.

**The probe nearly produced a garbage result.** Qwen3.5 defaults thinking **on**
in llama.cpp's chat template: the first test returned an **empty** `content`
after 200 tokens of `reasoning_content`, finish_reason `length`. Unnoticed, all
150 questions would have scored near zero for a reason with nothing to do with
the model. The reference arm ran `enable_thinking: false`, so matching it via
`chat_template_kwargs` was a fairness requirement rather than a tweak. Any
cross-stack comparison has to verify that the *chat template* agrees, not just
that the endpoint answers.

---

## 23. DFlash2: the drafter now exists, and it is a silent no-op in oMLX

Backlog B4 was parked because "`dflash_draft_model` needs a purpose-built
block-diffusion draft checkpoint and no local model qualifies". That is no longer
true — `z-lab` publishes a DFlash2 drafter for **exactly** `Qwen/Qwen3.8-27B`, and
MLX builds of it exist. So the stated blocker lifted. The result is still no.

**Assembling it takes three repos**, none of which is sufficient alone:
`ProCreations/Qwen3.8-27B-DFlash2-MLXFast-Q4` has 4-bit weights and **no
config.json**; `KaedeTai/dflash2-mlx-quantized-draft` has the config and **no
weights**; `cfontes/qwen3.8-27b-mlx-dflash2` is an MLX **port of the code**. The
assembled drafter is architecturally sound: 175 tensors, 5 layers, 94 quantised
tensors at 4-bit/group-64, hooking target layers 5–61 against the 27B's 64, with
`hidden_size` 5120 matching on both sides.

**oMLX only scans models at startup.** The drafter was invisible until a restart
via `POST /admin/api/server/restart`, after which oMLX registered it correctly as
`is_helper: True`, `engine_type: batched`, 1.24 GB. An earlier conclusion that
oMLX "cannot consume it" was premature and wrong — it simply had not looked.

**It configures cleanly and does nothing.** oMLX accepted
`dflash_enabled: true` with the drafter (it enforces exclusivity with MTP —
"choose one speculative-decoding path"), reloaded without error, and then decoded
at dense speed:

| configuration | tok/s |
|---|---|
| dense baseline (§2) | ~17.3 |
| **DFlash2-Q4 drafter** | **17.9** |
| DFlash2-Q4 with `dflash_block_size: 8` | 17.6 |
| **shipped MTP** | **31.1** |

**0.58× MTP, and indistinguishable from no speculative decoding at all.** Setting
`dflash_block_size` to the drafter's own 8 changed nothing. oMLX evidently falls
back to dense when the drafter is not in the format its DFlash path expects —
`DFlash2DraftModel` / `model_type: qwen3` is the mlx-lm and sglang shape, whereas
oMLX's working MTP drafter declares the native `model_type: qwen3_5_mtp` with
`text_config`/`vision_config`. No oMLX-native DFlash drafter exists publicly for
any model.

**This is the worst failure mode there is: it looks like success.** No error at
configuration, no error at load, no warning in the settings readback — only a
throughput number that anyone not measuring would never see. Anything switched on
here has to be verified by measurement, not by the absence of an error.

**Where the attractive number came from.** A third-party benchmark on this exact
hardware (M5 Max, 128 GB, mlx-lm 0.31.3) reports DFlash2 at **76.1 tok/s** with a
quantised drafter, 1.53–1.87× over dense across three 4-bit 27B targets. Those
runs are raw `mlx-lm` plus the community MLX port — **a third serving stack**.
That puts DFlash2 exactly where the GGUF lane ended up in §22: a real speedup,
reachable only by maintaining another stack. The same answer applies.

**B4 closes.** Not "no drafter exists" any more, but "oMLX cannot use the
drafters that exist, and the shipped MTP is 1.7× faster than what we can
actually run". Re-open only if oMLX ships native DFlash drafter support, at which
point the assembled drafter is already on disk at
`~/.omlx/models/ProCreations/Qwen3.8-27B-DFlash2-Q4`.

**Byproduct worth keeping:** `POST /admin/api/server/restart` exists and is
graceful — the server was back in ~30 s and re-registered every model and
profile. That is the only way to make oMLX notice a hand-placed model directory.

---

## 24. What a full agentic session revealed about the setup

A complete Spec Kit run — constitution through implement, 32 tasks, 12 modules,
52 tests, ~28 min on `qwen-code` — used as a load test of the stack rather than
as a project. Three findings generalise beyond it.

### The dominant failure mode of this stack is "configured and inert"

Five instances now, none of which raised an error:

| | what was configured | what actually happened |
|---|---|---|
| §7 | profile temperature | client default silently replaced it |
| §16 | `context_window_fallbacks` | inert without `enable_pre_call_checks` |
| §23 | DFlash2 drafter | loaded, registered, decoded at dense speed |
| §24 | speckit commands → `speckit` agent | ran on whichever agent was current |
| §24 | `LITELLM_LOCAL_KEY` in `zshrc` | invisible to non-interactive shells |

Every one presented as success, or as an unrelated symptom, and every one was
found by measuring rather than by reading config. **On this stack, enabling
something and observing no error is not evidence that it is on.** That is now
the single most repeated lesson in this document and it deserves tooling rather
than vigilance.

### Tests passed and both real defects still shipped

52 tests, 0 failures, and the two bugs a human found in under a minute of play
both survived:

- **Non-uniform canvas scale** — `setTransform` scaled X and Y independently, so
  every circle rendered as a ~2.8:1 ellipse. No test asserted the transform was
  uniform, because nothing in the spec said it had to be.
- **A units mismatch** — constants documented `px/step` were tuned for 60 Hz
  while the loop ran at 120 Hz, making everything move at double speed. This
  passed every test *because the tests asserted per-step values that were
  consistently wrong together.*

The second is the instructive one. The suite verified **internal consistency**,
not **external correctness**: it never asked how long a pipe takes to cross the
screen in seconds. A model will happily produce a self-consistent world with the
wrong constant in it, and a test suite written by the same model in the same
context will agree with it. **At least one assertion per subsystem should be in
human-meaningful units** — seconds, pixels of travel, real-world rates — because
those are the ones a self-consistent error cannot satisfy.

Neither bug was an implementation slip. Both were specification gaps, which is
also why they were invisible to a phase (`analyze`) that checks artifacts
against each other rather than against reality.

### The verifier that was built for exactly this never ran

`tools/visual_critic.py` — screenshot each state, critique against a written
standard — was built, tested end to end, and then **never invoked once** during
the session. `visual/reports/` was empty. The oval bird was found by eye.

This is the same shape as §17's result about best-of-N, arriving from the
opposite direction: there, a verifier existed and the economics did not justify
using it; here, the economics were excellent and the loop was simply not part of
the workflow. **A verifier that is not a gate is a verifier that does not run.**

### Token shape, for capacity planning

| phase | model | calls | prompt tok | completion tok |
|---|---|---|---|---|
| spec / plan / tasks | `qwen-reason` | 52 | 2,824,527 | **99,889** |
| implement | `qwen-code` | 256 | **8,470,981** | 61,477 |

The reasoning phases produced *more* output in a fifth of the calls — thinking
tokens doing real work. Implement is prompt-dominated at a 138:1 ratio, which is
the agentic loop resending context and is exactly the regime §20's 86.7%
prefix-cache hit rate makes affordable. Without that cache this session would
have been dominated by re-prefill.

### A doctor for it — and the doctor had the bug

`bench/doctor.py` asserts the stack is doing what it is configured to do, in
three layers matching the rates at which they change: **harness** (opencode
today, something else later), **proxy** (the LiteLLM role aliases — the constant
every harness and engine meets), **engine** (oMLX today, perhaps Ollama
alongside). Engine checks are registered rather than hardcoded so a second
engine is an addition.

Each result is labelled `obs` or `cfg`, because "I measured this" and "I read
this in a file" are not equally good evidence and the whole §24 pattern is
config that reads correctly and behaves wrongly. 16 checks, 11 observed, ~16 s.

Validated by **fault injection**, not by passing: disabling MTP drops the 8-bit
from 37.7 to 17.8 tok/s and the check fails; pinning an agent into a Spec Kit
command file is caught as upgrade-fragile.

**The third injection exposed the tool repeating the bug it was written for.**
The env check ran `zsh -c 'printf %s "$VAR"'` and inherited `$VAR` from the
calling process, so it passed even with the variable deleted from `shell/env` —
a check that could never fail, reporting success. Fixed with `env -u VAR` so the
child must re-derive it from a startup file. That a tool built specifically to
detect inert configuration shipped inert is the strongest available argument for
the rule it enforces: **a check that has never been observed to fail has not
been tested, it has only been run.**

---

## 25. Spec Kit against no Spec Kit: one run each, and the unaided one was cleaner

An A/B on whether the GitHub Spec Kit workflow earns its cost in this setup.
Same game, same models, same standards, same verification tooling; only the
workflow differed.

**Controls, stated because they decide whether the result means anything.** Run
B got run A's constitution verbatim as `AGENTS.md` and the same
`visual_critic.py`, so standards and verification were held constant rather than
being things Spec Kit uniquely supplies. B's brief was A's `/speckit.specify`
and `/speckit.plan` text verbatim, carrying **no knowledge of A's defects** — a
brief that warned about them would have made B win for a reason unrelated to
process. B was "ad-hoc plan-then-build in chat": the reasoner planned, the coder
implemented, no phases and no artifacts.

| | A — Spec Kit | B — ad-hoc |
|---|---|---|
| modules / source lines | 13 / 901 | **7 / 613** |
| tests | 60 | **29** |
| spec artifacts | 979 lines | 0 |
| defects reaching a human | **2** | **0** |
| rework rounds | 2 | **none** |

**B avoided both of A's defects outright**, and they were the two this document
spent §24 on:

    A   ctx.setTransform(sx, 0, 0, sy, 0, 0)      every circle a 2.8:1 ellipse
    B   ctx.setTransform(dpr, 0, 0, dpr, 0, 0)    uniform

    A   gravity: 0.25    px/step, tuned for 60 Hz, loop ran at 120
    B   gravity: 1800,   px/s^2, integrated with an explicit dt

B's config header states the principle unprompted: *"Physics is expressed in
per-second units and integrated with an explicit dt, so logic is independent of
frame rate."* That is the fix A had to be told to make, expressed as *fix the
bug class, not the numbers* — and B arrived at it without being asked.

**The one mechanism difference that is directly observable**, as opposed to
inferred: B wrote `test/constitution.test.js`, asserting against the standards
document — five colour properties declared, accent not reused for hazards,
spacing on the 4 px scale, and *"physics is expressed in per-second units, not
per-frame"*. B wrote fewer than half as many tests as A and spent some of them
on **external correctness against the written standard**, which is precisely the
gap §24 identified in A, where 60 tests verified internal consistency and caught
neither real bug.

### What this does not establish

**Causation. One run against one run.** §8's lesson applies with far more force
here than it did to a 500-question suite: if that could not resolve two points,
a single build each cannot resolve a workflow. Zero-versus-two is a wide gap and
it is still one sample, at temperature 0.7, from a model measured at 63.3% on
livecodebench. **Sampling is a live explanation and has not been excluded.**

Three other hypotheses, none tested: that Spec Kit's artifacts act as a lossy
compression step in front of a 131k-context model that did not need compressing;
that 32 tasks across 7 phases create 32 narrow contexts in which cross-cutting
decisions like "uniform scale" belong to no single task; or that making the
standard executable is the whole of the effect and is available to either
workflow. Settling this needs repeat runs each way, which is affordable and has
not been done.

**A prediction of mine was falsified, which is the useful part.** Before the run
I predicted B would hit the same two defect classes, reasoning that both were
specification gaps and an ad-hoc plan was no more likely to close them than
Spec Kit's phases. It hit neither. Recording that matters more than the result,
because the reasoning felt sound and was not.

**The cost comparison was lost, through my own error.** A spend marker was set
on the LiteLLM log so B's tokens would be attributable, but B ran against the
direct `omlx/` provider rather than the proxy, and oMLX's own counters had been
reset by an unrelated server restart. Session span was 1 h 50 m wall-clock with
147 `qwen-code` and 11 `qwen-reason` calls, but that includes idle time and is
not comparable to A's measured ~28 min of implement. **An instrument that only
covers one of two possible paths does not measure the thing it was pointed at** —
the same shape of error as the doctor's env check in §24.

### Disposition

**Use Spec Kit selectively rather than by default.** It earns its cost where the
artifacts are the deliverable, or where several people must agree on a spec
before code exists. For solo build-and-iterate against a written standard, one
run each says it cost 979 lines of artifacts and 31 extra tests without buying
defect protection — and that is a weak claim on one sample, so the disposition
is "stop defaulting to it", not "stop using it".

**The transferable habit is B's, not the workflow's**: tests that assert against
the standards document. That is available in either workflow and belongs in the
constitution regardless of which one is chosen.

## 26. Qwen3.8-Flash-Next: fast, genuinely accelerated, and it cannot share the machine

§22 closed "parameter count is not the lever on 128 GB" against GGUF MoEs and
dismissed this checkpoint in passing, on the grounds that `qwen4_exp` is "a
different architecture, not a scaled-up Qwen3.8". That was the right reason to
test it rather than to skip it: three of every four layers are Gated DeltaNet
with a fixed recurrent state, so it does not obey §22's arithmetic. Measured with
`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` (106.3 GB on disk, 125B total / 6B active,
plus a 51.2B hashed n-gram table and a 4B Lightning MTP head).

**Two of the three questions came back positive, and the third disqualifies it
from the lineup as it stands.**

### MTP is real here, and it is worth 1.87x

Unlike the 8-bit — whose declared MTP layers have no tensors, so its win comes
from a separate `Qwen3.8-27B-MTP-8bit` drafter (§H) — this checkpoint's
in-checkpoint Lightning head works. Crossed against the vendor's presence
penalty, 5 repeats per cell, 400 generated tokens
(`results/fn_mtp_check.json`):

| `mtp_enabled` | `presence_penalty` | tok/s | stdev |
|---|---|---|---|
| True | 0.0 | **74.57** | 4.02 |
| True | 1.5 | 74.07 | 2.44 |
| False | 0.0 | 39.97 | 1.24 |
| False | 1.5 | 39.43 | 0.58 |

**§7's rule needs narrowing.** §7 established that a non-zero presence penalty
costs MTP its entire win, and that no profile may set one. That holds for
drafter-based speculation and does **not** hold for an in-checkpoint Lightning
head: the vendor's `presence_penalty: 1.5` costs 1% here, inside the noise. The
`fn-*` profiles still ship 0.0 for comparability with every other arm, but
`profiles/flashnext.py` no longer rejects the vendor value, and `repetition_`
and `frequency_penalty` stay rejected because they were not the ones measured.

### Decode is the fast tier's, not the quality tier's

Same instrument, same prompt, 400 tokens, 5 repeats
(`results/fn_decode_baselines.json`):

| model | decode tok/s | resident |
|---|---|---|
| Qwen3.8-27B-8bit (drafter MTP) | 43.67 | 28.2 GB |
| Qwen3.8-27B-oQ4e-mtp | 71.29 | 16.0 GB |
| **Qwen3.8-Flash-Next-oQ4e-mtp** | **74.57** | 69.4 GB |

So it decodes 1.71x the shipped quality tier and 4.6% faster than the existing
speed tier — for 4.3x the speed tier's memory. On throughput alone it buys
nothing the lineup does not already have.

**oMLX's own throughput harness cannot measure it single-stream.** Every
`bench/throughput.py` run with `batch_sizes=[]` returned a bare `error` with no
message in ~6 s, while the same request with `batch_sizes=[2,4,8]` completed.
The batch request's own single-stream row is unusable as a comparison: it
reported 40.0 tok/s and then 19.5 tok/s for identical configuration on two
consecutive runs. The numbers above come from `timed_chat` instead, which is why
they are not comparable to `tp_mtp`'s.

### Three memory ceilings, and the two that matter are not the documented one

| ceiling | value | what it governs |
|---|---|---|
| `final_ceiling` | 115.45 GB | what `force_ssd_offload` consults |
| `metal_cap` | 107.52 GB | what actually admits a load |
| dynamic | 91.29 GB | moves with reclaimable host RAM |

An earlier draft of `profiles/flashnext.py` claimed §H's 107.52 GB was stale
because `health()["engine_pool"]["final_ceiling"]` reports 115.45 GB. **§H was
right and that draft was wrong.** `final_ceiling` is not exposed as the binding
figure and is not the one the guard enforces; `metal_cap` is, and the dynamic
ceiling can sit 16 GB below it depending on what else is running. The only place
any of them is visible is a refusal message.

**The PLE offload has to be asked for, and the default is unusable.** oMLX only
forces the n-gram table to SSD when the resident figure exceeds `final_ceiling`
and the mmap figure does not. At 111.6 GB estimated it fits, so nothing fires.
Left alone the model loads with the table resident (99.21 GB, 103.1 s) and then
oMLX's *prefill* guard rejects even a trivial prompt, because nothing is left for
KV. Offloaded it is 69.37 GB, loads in 30.9 s cold, and works. There is no
configuration in between.

### It does not coexist — and this is what closes it

`results/flashnext_residency.json`, alternating 6000-token prompts against the
8-bit for 3 rounds:

- **An unload does not release synchronously.** Loading immediately after one was
  refused against the dynamic ceiling while the pool still reported the old
  figure. Every script here now waits for `current_model_memory` to drain.
- **3 evictions across 6 calls.** Both models can be held (69.4 + 28.2 GB fits
  under the 107.52 GB cap), but a call that lands on Flash-Next costs a median
  **63.5 s** against the 27B's 3.9 s, and the reload dominates that, not the
  prefill. That is 3x the ~20 s alternation that retired Coder-Next (A2c).
- **The weights are not what fails to fit — the KV is.** Two resident models
  leave ~10 GB, and a 6000-token prompt does not fit in it. This is §18's prefill
  guard, in the shape §18 predicted.

### The refusal was a pinning artifact, and oMLX is already a llama-swap

A first draft of this section read the failed load as "the admission guard does
not evict to make room, it refuses". **That is wrong, and the correction matters
more than the original claim.** All three lineup models carry `is_pinned: true`;
`engine_pool._find_lru_victim` skips pinned, in-use, and actively-generating
entries; so with the whole lineup pinned there was nothing evictable and the load
raised `InsufficientMemoryError` — whose message ends "or unload another model".

(The field is spelled two ways, which costs a query to discover: `pinned` in
`/admin/api/models`, `is_pinned` in a model's settings and in the PATCH body.)

Everything a model swapper needs is already in the pool:

| capability | where | state on this machine |
|---|---|---|
| LRU eviction, skipping pinned / in-use / active | `engine_pool._find_lru_victim` | active |
| evicts to the soft watermark *before* new weights allocate | admission path | active |
| per-model pinning, preloaded at startup | `is_pinned`, `preload_pinned_models()` | all 3 lineup models pinned |
| per-model and global idle TTL | `ttl_seconds`, `idle_timeout_seconds` | **both unset — never auto-unloads** |
| guard aggressiveness | `memory.memory_guard_tier` | `balanced` (safe/balanced/aggressive) |

**So the 3-of-6 evictions were that mechanism running, not a failure of it.** The
8-bit is pinned and Flash-Next is not, which made Flash-Next the only possible
victim: reloaded on its turn, evicted on the 27B's. The measurement is therefore
better read as **the price of automatic swapping on this hardware, 63.5 s versus
3.9 s resident** — not as evidence that swapping is missing.

**Unpinning the lineup would not buy coexistence.** It converts a loud refusal
into quiet thrashing at the same 63.5 s. And an external swapper (llama-swap and
kin) is a step backwards here: it supervises one *process* per model, so it either
duplicates the 69 GB or drops the oQ quant, in-checkpoint MTP and PLE offload that
make this checkpoint viable at all, and it cannot reach inside oMLX's pool.

**The circularity worth naming:** cold load 30.9 s, warm 12 s. A fast swap needs
~69 GB to stay in the page cache, which is the memory the swap was freeing.
Swapping here can be made deliberate, not cheap.

### Disposition

**Not a tier, on the evidence so far.** It is a replacement-only model that
decodes like the 16 GB fast tier while occupying 69.4 GB and evicting everything
else. The `fn-*` proxy entries exist for benchmarking and are deliberately wired
to no role alias.

**What is still unmeasured, and could still change the verdict:** the axis the
vendor actually claims. DeepSWE 58.7 vs 42.2 and JobBench 55.7 vs 33.4 are
agentic, and §14 found livecodebench blind to exactly that. `task_flashnext`
(needs the proxy restarted to pick up the `fn-*` entries) and the paired code
suite against `acc_ship_code` are both still to run. If the agentic gap is real
and large, a 63.5 s model swap on an explicit "hand this to the big model"
gesture is a different proposition from a 63.5 s swap on every routing decision —
which is the mechanism the backlog now carries as A6c.

**The cheapest lever found is `ttl_seconds`, and it is unset.** The waste is not
the swap, it is holding 69.4 GB after the last agentic call; a per-model TTL makes
the model self-evicting and costs nothing while it is idle. Pinning policy then
decides who the victim is, which is a routing decision wearing a memory setting's
clothes. Raising `memory_guard_tier` from `balanced` to `aggressive` is the third
lever and the one to reach for last, because it buys headroom by shrinking exactly
the prefill margin §18 exists to defend.

**Thinking works and costs 3.1x the tokens.** `results/fn_thinking.json`, 4 tasks
x 5 repeats x 3 arms: thinking-off 48.91 tok/s at 77 median completion tokens,
thinking-on 44.23 tok/s at 171, no cap hits and no empty completions in 60 calls.
The template defaults thinking ON at `reasoning_effort: xhigh`, the inverse of
every other model here, and `bench/accuracy.py` has no `chat_template_kwargs`
path — so the preflight in `bench/flashnext_thinking_ab.py` gates the code suite
rather than trusting it. It passes: thinking-off emits 0 reasoning characters
against thinking-on's 393.

---

## 27. Flash-Next, closed: it works, and it cannot be wired

§26 measured three of four axes and left the agentic one open behind a proxy
restart. A reboot resolved that, the axis ran, and the run turned up enough
defects in the instruments that §26's headline has to be withdrawn. The
conclusion survives; almost none of the numbers under it do.

**The one-line answer: it is 1.41x faster than the shipped 8-bit at
indistinguishable quality, and it can only serve when nothing else is resident,
so it earns no tier.**

### The agentic axis: no gap, on a saturated instrument

`bench/taskbench.py` at 3 repeats through `fn-agent` (`results/task_flashnext.json`):

| | drawio | puml | pycode | toolcall | total |
|---|---|---|---|---|---|
| flashnext | 100% | 100% | 100% | 80% | 78/81 = 96% |

McNemar against every arm on disk: **p = 1.00000 for all three** — `coder` (the
shipped 8-bit), `fast` (oQ4e) and `oqcode`. The vendor's claimed agentic gaps are
DeepSWE +16.5 and JobBench +22.3, both above this task set's stated ~15-point
resolution, so if they transferred the instrument should have seen them.

It did not, and the honest reason is that **taskbench is saturated**: drawio,
puml and pycode are 100% for all four arms, so 22 of 27 tasks carry no signal and
only the 5 toolcall tasks discriminate. This is "no evidence of the claimed gap",
not "the gap is disproven". §21 already warned this set mainly measures whether a
profile is wired correctly; that limit is now load-bearing rather than academic.

The single failure is consistent and informative: `htool-escape` failed 3/3 with
`wrong_function: read_file` — identical reason, identical 52 completion tokens,
identical 1.7 s. With only `edit_file` in the schema it invented a tool to read
the file first. `tool-edit` and `tool-edit2` pass with the same tool and the same
verifier, so this is not general tool-call weakness; it is triggered by a prompt
that stresses exactness ("quotes and backslashes that must survive exactly").
The same bias showed up unprompted during the truncation probe below: handed 16k
of source with no instruction and no need for tools, one of six replies came back
`finish_reason: tool_calls` — "I'll start by exploring the repository structure".
**A model that reaches for tools unbidden, including ones not in its schema, is a
specific hazard in an agent loop**, and it is the one quality question left open.

### Three corrections to §26

**1. The decode figures were measured on generations that never happened.**
`bench/throughput.py` reported 21.0 tok/s for Flash-Next at pp=16384. The
underlying payload says `completion_tokens: 2` against a requested 128. A rate
over two tokens is 1/TPOT with first-token settling folded in, not a decode rate.
Across 11 runs at 16k the model returned 1, 2, 3, 47, 48, 50 or 128 tokens; every
other model on this machine returns the full 128 every time. Split on that:

```
truncated (<10 tok)   18.8  19.4  19.8  21.0  21.3
real (>=47 tok)       36.3  37.9  41.0  43.7  45.3  52.5     median 42.4
27B 8-bit control           32.4  33.2  33.3                 median 33.2
oQ4e fast tier              58.8
```

The apparent "decode collapses at long context" was five truncated runs. The real
figure is ~42 against the 8-bit's 33.2 — a win, but a smaller one than §26's
74.57, which came from `timed_chat` and was never comparable to `tp_*` anyway.
The guard added to `bench/throughput.py` flags exactly these rows and no others
(7 flagged, 50 passed, across every `results/tp_*.json` on disk).

**2. There are two ceilings, not three, and the third was a unit error.**
§26 reported "final_ceiling (115.45) is what force_ssd_offload consults,
metal_cap (107.52) is what admits a load". Those are the same number:

```
115,448,725,504 bytes = 115.45 GB (decimal)  = 107.52 GiB (binary)
```

`health()` reports it in decimal GB; the guard prints it in GiB and labels it
"GB". oMLX mixes the two units in its own messages, so any figure read off a
guard string has to be checked against `health()` in bytes before it is compared
to anything.

**3. The 63.5 s swap is a cold-PLE number.** The PLE's SSD cache survives unload
and reload, so only the first use after a boot pays for it: prefill at 16k is
395-515 tok/s cold against 1070-1244 warm, and TTFT 31.8-41.5 s against
13.2-15.3 s. Nine reload-and-prefill cycles ran 26-31 s apart end to end. This is
inferred from wall-clock rather than instrumented, so treat ~31 s as an upper
bound on the warm cycle rather than a measurement.

### There is no truncation defect — that was the harness

The 1-3 token generations appear only inside oMLX's bench task. Driven through
LiteLLM at the same 16k prompt (`results/fn_truncation2.json`), `fn-agent`
returned **512, 512, 81, 512, 512, 512** bare and **512 x 6** instructed: 0 of 12
short. The control rules out prompt shape as well — the shipped 8-bit on the
*same* bare corpus returned 331-512, also never short. So Flash-Next generates
normally on the serving path, and §26's decode numbers were the only casualty.

That probe also produced the cleanest speed comparison of the exercise, on the
path a client actually uses, 16k prompt to 512 tokens:

```
fn-agent    12.2  12.2  12.4  12.5  12.6  12.9   median 12.45 s
qwen-agent  17.4  17.5  18.0                     median 17.50 s   -> 1.41x
```

Caveat: Flash-Next served alone and the 8-bit served with the lineup resident, so
the memory pressure differs and 1.41x is indicative rather than controlled.

### Why it cannot be wired: admitted, then unable to serve

§26 said "the weights of both models fit; the two KV caches do not". That is
right, and the mechanism is worse than it sounds. `is_pinned` and `ttl_seconds`
turn out to be ordinary per-model settings, so the lineup can be recomposed
without a restart — which makes the pairing §26 never tested cheap to test:

```
Qwen3.8-27B-8bit  28.29 GiB + Flash-Next 72.65 GiB = 101.50 GiB loaded
                                       vs 107.52 GiB cap -> 6.02 GiB headroom
```

Both models load. Then **all 8 alternating 16k calls were rejected, for both
models** (`results/fn_coexist.json`):

```
qwen-agent  HTTP 400  predicted peak ~98.99 GB (current 97.97 + KV 1.01)
fn-agent    HTTP 400  predicted peak ~98.42 GB (current 97.99 + KV 0.44)
```

Note what is rejected: **the shipped 8-bit stops working too.** Co-residency does
not make Flash-Next slow, it takes production down with it. And note what does
the rejecting — a predicted peak near 99 GB is comfortably under the 115.45 GB
admission cap, so the binding constraint is the dynamic ceiling of 91.29 recorded
in §18, not the cap that let the model load:

```
dynamic ceiling    91.29 GB   <- rejects a prefill
admission cap     115.45 GB   <- admits a load
```

**A model can be admitted and then be unable to do anything.** That gap is the
trap, and it is the general lesson rather than a Flash-Next one: any future
>70 GB candidate has to be tested by serving a realistic prompt while the lineup
is resident, not by checking that it loads.

With the lineup pinned as shipped, every `fn-agent` call returns HTTP 507 before
the model is even loaded — `projected memory 124.35GB would exceed the metal_cap
memory ceiling 107.52GB`. That message names `iogpu.wired_limit_mb` as the lever.
It is not one here: the kernel limit is currently `0` (default, 84% of 128 GiB),
admitting 124.35 GiB would need it at ~97% of RAM leaving ~3.6 GiB for macOS and
Docker, and it would not help anyway, because the ceiling that rejects the
prefill sits *below* the one the lever raises.

### Verdict

Retired, like Coder-Next before it, on residency rather than on quality — but on
a sharper measurement: not "swapping is expensive" (that argument was weaker than
§26 made it look) but "it cannot be co-resident at all, and trying breaks the
model that works". The `fn-*` profiles stay stored and served, wired to nothing.

Left open deliberately: the tool-call bias above. It is the only quality concern
this run raised, and it does not need settling while the arm is unwired.

### Instrument defects found by this run

- **`bench/throughput.py` reported a decode rate from a 2-token generation** with
  no warning, which is what corrupted §26. Now carries `gen_tokens`/`gen_short`
  in every row, a `gen tok` column, and an explicit SHORT GENERATION block.
  `bench/report.py` still reads `decode_tps` without consulting the flag.
- **`bench/flashnext_overnight.sh` phase 1 never compared anything.**
  `taskbench compare` takes labels and prefixes `task_` itself; the loop passed
  `task_coder`, so it looked for `task_task_coder.json` — and a `2>/dev/null`
  turned the `FileNotFoundError` into "(compare failed, skipped)". Both fixed.
  The measurement had been fine all along.
- **The thinking A/B summary asserted a cost regardless of direction**, printing
  "presence_penalty 1.5 costs -15% of decode (41.23 -> 47.35 tok/s)" for a 15%
  gain. Now branches on the sign and says so when the gap is inside noise.

---

## 28. The omlx.ai leaderboard is prior art, and it is mostly misconfigured

§11 records that oMLX uploads every accuracy suite of >=100 questions to
`omlx.ai` with no opt-out. The same board is readable, and it was worth reading
*before* spending GPU hours: it carries 7,228 intelligence results, 80 of them on
Flash-Next variants, including the exact checkpoint on this disk.

### It already answered the suite we were about to authorise

Backlog A6 held an ~8 h paired code suite pending authorisation, described as
confirmatory against the vendor's livecodebench v6 claim of 91.9 vs 90.3.
`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` is already on the board at **61.0%** on
livecodebench (100 questions), against this repo's 59.8% for the shipped 8-bit
(299/500, §13). The arithmetic kills the run outright:

```
299/500 vs 61/100            z = 0.22, p = 0.82
95% CI on 61/100             [51.4, 70.6]   -- 59.8 sits in the middle
min detectable gap, n=500    8.7 points
min detectable gap, n=1054   6.0 points     -- the ENTIRE dataset
n/arm for the vendor's 1.6   ~14,700
```

livecodebench has 1,054 questions. **The instrument's floor is ~6 points and the
effect is ~1.2.** No run of that suite at any sample size available could resolve
it, so the 8 h was not confirmatory, it was uninterpretable. This generalises:
before commissioning a suite, compute what it can detect. §13's -16.6 for
Coder-Next was detectable; most things are not.

### Treat published scores as configuration reports, not model scores

The same checkpoint appears at MMLU-Pro **82.8%** (n=1000) and **69.7%** (n=300)
on the same day. The 82.8 run has thinking on with a 8192-token budget; the 69.7
run has `reasoning_parser: qwen_3` where working runs use `qwen_3_5`, and it
completed 300 questions in 4.0 minutes — impossible for a 125B model unless the
think block was being graded as the answer. That is trap #2 from backlog A6
happening to somebody else, on an **M5 Max 40c / 128 GB / oMLX 0.6.4** — this
machine's exact specification.

Six Flash-Next runs on the board score <=1%, and their settings are diagnostic:

| what collapsed | config signature | reading |
|---|---|---|
| HumanEval 0.0, MBPP 0.0 | `temperature 0.1, top_k 100, repetition_penalty 1.1` | off-checkpoint sampling plus a penalty; `profiles/flashnext.py` already bans exactly this |
| ARC-C 0.0 | the only run in the set with `specprefill_enabled: true` | the same checkpoint scores 94.0 without it |
| LCB 1.0, MBPP 0.0, HumanEval 0.0 | `mtp_enabled: false`, otherwise sane | the uploader's MTP build scores 50.0/89.6 — a broken build, not a bad config |

So the board is useful as **negative** evidence — it shows which levers destroy a
model and confirms bans this repo arrived at independently — and close to useless
as a ranking. Cross-run comparison is confounded by acceleration: the 56.0%
livecodebench run had TurboQuant KV 4-bit *and* SpecPrefill on, both retired here.

### The performance board is contaminated by the §27 defect

Community M5 Max figures for this checkpoint read TG 53.3 at 1k rising to 71.7 at
64k and 70.1 at 128k. Decode rising with context is not a thing; it is the same
short-generation artifact §27 found locally. **Our own five 2-token runs are now
on that board too** — `bench/throughput.py` uploads, `success_count: 1`, with the
machine `owner_hash`. Nothing on the performance board should be cited, ours
included, without the completion-token count behind it, which the board does not
show.

---

## 29. The A7 reason arms: OptiQ is dominated, gemma-4 wins, and mathqa lied

Both candidates from §28's search, run against the shipped 8-bit at the
incumbent's exact parameters — three suites, 500 samples, batch 8, thinking off,
deterministic sampling (`bench/a7_reason.sh`). Power was computed from the
stored per-question results *before* running, per backlog D3: mmlu_pro runs ~10%
discordant at n=500, so the floor is **~2.9 points**.

```
                 mmlu_pro   gsm8k   mathqa      resident
27B 8-bit           64.0     93.6     43.8       28.20 GiB
27B oQ4e            61.4     92.4     41.6       15.88 GiB
27B RTN 4-bit       59.8     91.8     42.2
OptiQ  (measured)   61.2     92.0     43.0       19.00 GiB
gemma-4-31B         73.0     97.4     27.0       21.88 GiB
```

### OptiQ: A2b answered negatively a second time, and it is strictly dominated

The leaderboard's **65.3 did not replicate: we measure 61.2**, a 4.1-point
overstatement, and §28's rule about treating those rows as configuration reports
rather than model scores is now demonstrated rather than argued.

| | verdict |
|---|---|
| vs the 8-bit | pooled McNemar **p = 0.026**, the 8-bit is better (mmlu_pro p = 0.038) |
| vs oQ4e | pooled **p = 0.797**, indistinguishable (mmlu_pro 61.2 vs 61.4, p = 1.0) |

So KL-divergence-driven per-layer allocation lands exactly where `oq4e.py`'s
simpler allocation landed, and both sit below the 8-bit. A2b asked whether
data-driven allocation recovers the reasoning 4-bit costs. Asked twice now, with
two different methods, answered no twice.

**It is not merely equal to oQ4e, it is dominated by it**: same reasoning, 3.1 GiB
larger, and **no speculative decoding at all** against oQ4e's measured 1.73x
(§A7b — the MTPLX side-car cannot be activated because no published repo ships
`mtplx_runtime.json`). There is no configuration in which it is the better
choice. Retired.

### gemma-4-31B beats the shipped 8-bit on reasoning, at 78% of its size

```
mmlu_pro   73.0 vs 64.0   +9.0   p = 0.00006
gsm8k      97.4 vs 93.6   +3.8   p = 0.00088
```

Both clear the 2.9-point floor comfortably and both are the largest margins any
candidate has produced here. The claimed +11 on mmlu_pro came in at +9.0, which
is the first time a leaderboard figure in this repo has been close to right.

### mathqa 27.0 is a harness artifact, and the pooled p-value is a trap

Taken at face value the arms tie: **pooled McNemar p = 0.293, "no significant
difference"**, because mathqa's -16.8 cancels the two wins. That verdict is
wrong, and the way it is wrong is the point.

gemma answers mmlu_pro — the *same* multiple-choice "Answer:" format — in a
single character and wins it. On mathqa it writes ~342 characters of derivation
instead, and **210 of 500 responses yield no extractable letter** against the
8-bit's 2. Three hypotheses were tested and the first two were wrong:

1. *Mis-parsing.* Re-extracting a final letter with four patterns recovered
   **+0.2 points**. The letters genuinely are not in the stored text.
2. *A hard token cap.* Only 1% of responses sit within 10% of the longest, so
   there is no pile-up at a ceiling. This test was itself invalid — the stored
   `raw_response` is truncated for storage independently of the generation
   limit, so length statistics on stored text cannot reveal a cap.
3. *The generation budget.* Settled by re-running the failures through the
   serving path with 1500 tokens:

```
40 previously-WRONG mathqa items, re-run with a 1500-token budget
  now correct   27/40 = 68%
  still capped  13/40  -- every one finish_reason=length
  genuinely wrong 0/40
projected mathqa  27.0% -> ~76.3%   (8-bit 43.8%)
```

**Not one re-run item was wrong. They were correct or still truncated.** The
mathqa suite allots a budget sized for models that emit one letter; any model
that reasons before answering scores near zero on it. The 8-bit and OptiQ answer
in 1 character and never notice.

So the honest reading of the reason arms is **three wins for gemma-4-31B, not
two wins and a loss**, and `paired_compare.py`'s pooled figure should not be
read without its per-suite table — exactly the warning §27 added to taskbench's
`compare` for the same reason.

### What this does not settle

- **Instruction-following is a real flag.** "Answer with just the letter" was
  ignored on every mathqa item. That is harmless under a generous budget and
  directly harmful in an agent loop, where "do X and nothing else" is the normal
  shape of a request. It belongs in taskbench, not in an accuracy suite.
- The code and agentic axes are untouched. gemma has **no livecodebench figure
  anywhere**, including the leaderboard, and that is the suite that separated the
  last three candidates.
- Tokenizer cost still applies: ~9% denser on code (§A7), so equal context
  windows hold less repository.

### Instrument defect: the mathqa budget

`bench/accuracy.py` passes no `max_tokens`; the budget is the oMLX suite's own,
and it is sized for single-letter answers. Any candidate that reasons before
answering will be scored as catastrophically bad at mathqa, and the failure is
silent — the score simply comes back low. This is the third scoring instrument
in this repo found to mislead rather than fail (after `throughput.py` §27 and
taskbench's validity-only verifiers §27). Recorded in backlog D5.

---

## 30. gemma-4-31B wins both measured axes, and costs 1.8x the decode to do it

§29 left the code axis open, and noted that gemma-4-31B had **no livecodebench
figure anywhere**, including omlx.ai — the first candidate here with no prior art
to read. Measured at the incumbent's parameters (500 samples, batch 8, thinking
off, deterministic), against the shipped 8-bit:

```
                 ship 8-bit   gemma-4-31B    delta        p
humaneval           93.9         95.1        +1.2     0.754
mbpp                80.4         85.2        +4.8     0.00316
livecodebench       59.8         73.4       +13.6     0.0
                                  pooled McNemar p = 0.00000
```

Paired power was computed first, from the stored per-question results:
livecodebench runs 17-21% discordant at n=500, so the floor is ~3.6-4.1 points.
**+13.6 is more than three times that floor**, and it is the largest margin any
candidate has produced in this repo — in the opposite direction from all of
them. For scale, against the arms already retired:

```
                    livecodebench   vs the 8-bit
Coder-Next 6-bit        43.2           -16.6     retired (A1/§13)
oQ4e                    54.0            -5.8     fast tier only
OptiQ                    n/a             n/a     retired on reasoning (§29)
gemma-4-31B             73.4           +13.6
```

Against oQ4e it is +19.4 on livecodebench and +6.6 on mbpp.

**The D5 check is clean this time**, and it was run before the score was read:
`empty_pred` is 0 on all three suites against the 8-bit's 0, and median response
lengths are comparable (livecodebench 2,028 against 2,325). The §29 mathqa
signature is absent, so these numbers mean what they say.

### The cost: no MTP, and it shows

```
                 decode t/s              prefill t/s @16k   resident
                 1k     4k     16k
27B 8-bit      32.3   33.2   34.0             793           28.20 GiB
gemma-4-31B    21.3   20.6   18.5             617           21.88 GiB
```

All twelve rows report `gen_tokens: 128`, so §27's short-generation artifact is
excluded by the guard rather than by assumption.

gemma decodes at **0.54x the shipped 8-bit** at a 16k prompt. That is almost
exactly the 8-bit's own pre-MTP baseline of 17.3 (README), which is the point:
the 8-bit's 34.0 is 17.3 doubled by a drafter, and gemma has no MTP head and no
side-car, so it competes against an accelerated incumbent while unaccelerated.
Prefill is also 22% slower.

### So the trade is real, and it is not obviously worth taking

This is the first candidate that is genuinely better at the work and genuinely
slower at it. Every previous one was faster and worse (Coder-Next, oQ4e,
Flash-Next) or worse at everything (OptiQ), which made those decisions easy.

```
+13.6 livecodebench   +9.0 mmlu_pro   +4.8 mbpp   -6.3 GiB
                  against
          0.54x decode, 0.78x prefill
```

Nothing is wired on this evidence. What it justifies is measuring the two axes
still missing, not a swap:

- **Agentic.** taskbench cannot judge it yet: three of five categories are at
  100% for both existing arms (§27). This is now the blocking item, because the
  roles that would take gemma — `build`, `plan` — are agentic, and §14 already
  established livecodebench is blind to that axis.
- **Instruction-following**, flagged in §29: it ignored "Answer with just the
  letter" on every mathqa item. Under a generous budget that is harmless; in an
  agent loop, "do X and nothing else" is the normal shape of a request.
- **Context above 131072**, where its profiles are capped and nothing has run
  `bench/longctx_quality.py`.

A defensible intermediate reading, not yet acted on: quality-dominated and
latency-insensitive roles are exactly where a 0.54x decode is affordable and a
+13.6 is not, which is the same logic §15/§17 applied to best-of-N and the
inverse of the rule that gave oQ4e the speed-dominated work.

---

## 31. The agentic axis: gemma-4-31B is not worse, and taskbench has hit a structural limit

§30 made the agentic axis the blocking item for wiring gemma-4-31B. It ran.
Before it could, taskbench needed the rest of §27's work finished and two more
instrument bugs fixed — both of which would have decided the comparison wrongly.

### What was still broken in the instrument

- **Nothing verified that edges connect to real vertices.** A draw.io file could
  satisfy every count, geometry and style check with edges whose `source`/
  `target` named cells that do not exist, which renders as floating stubs.
- **`hdio-geom` asked for "non-overlapping" in its prompt and checked nothing.**
  Five vertices stacked at identical coordinates passed. Now verified by actual
  rectangle intersection.
- **Inconclusive counted as failure.** `compare` collapsed on `ok`, and a
  PlantUML `!include` the CDN would not serve has `ok=False`. On this very run
  that would have cost gemma four puml tasks for GitHub being unreachable.
  Inconclusive-for-either-arm tasks are now dropped from the pairing and
  reported.
- **Network flakiness scored as model failure.** The 8-bit's `hpuml-c4bound`
  returned exit_100 "No diagram found" in the same run where five sibling
  attempts were classified `network_include`. The CDN was intermittent and the
  reachability probe happened to succeed. The verifier now retries once before
  believing a failure on any artifact carrying a remote include.
- **The capability collapse saturates.** "Passed >=1 of N" reported 42/42 vs
  42/42 and zero discordant pairs while the 8-bit had two genuine failures gemma
  did not — because the 8-bit passed each on its other repeat. Per-attempt
  McNemar is now reported alongside, which keeps that signal and doubles the
  sample at repeats=2.

Task set grown 39 -> 44, with a CEILING tier requiring arithmetic on a tool
result (`cchain-compute`: the new value appears in neither prompt nor result and
must be computed), selection among distractors with exclusion rules
(`cchain-pick`), exact vertex counts with overlap and connectivity checks
(`cdio-grid`), and multi-constraint diagrams with forbidden constructs.

### The result

```
                              8-bit      gemma-4-31B
genuine task failures            2             0
network-inconclusive             2             4
per-attempt, 84 judged        0 to A        2 to B      McNemar p = 0.50
capability (>=1 of 2)          42/42        42/42
reliability (per attempt)      84/88        84/88   = 95% both
```

**gemma is not worse on the agentic axis, and every attempt that differed went
its way — 2 to 0 — but two flips is not significance.** Six one-way flips would
be needed. The honest verdict is "no regression detected, weak directional
evidence in gemma's favour", and it must not be reported as equivalence.

### §29's instruction-following flag does not reproduce

The concern from §29 was that gemma ignored "Answer with just the letter" on
every mathqa item, which would be dangerous in an agent loop. Against the five
tasks built for exactly that, gemma scored **2/2 on all five**, including the two
where the correct action is to call no tool at all:

```
bpy-nosort         forbids sorted()/sort()/heapq/Counter        PP
bpuml-forbid       forbids autonumber/skinparam/hex colours     PP
cpuml-multi        6 positive constraints + 2 forbidden         PP   (8-bit: FP)
bchain-contradict  must NOT edit when the premise is false      PP
chain-noresult     must NOT edit on an empty search             PP
```

So the mathqa behaviour was specific to a *format* instruction under a *starved*
budget (§29's ~150-token cap), not a general disregard for constraints. The
agentic risk that flag implied is not supported.

### The structural limit, stated plainly

Both arms sit at **95% per attempt** after three rounds of deliberate
hardening. Thirteen tasks that literally could not fail have been fixed, counts
and geometry and connectivity and negative constraints are all checked, and two
strong models still pass essentially everything.

That is not a verifier problem any more. **Single-turn, single-artifact tasks are
saturated at this model size**, and no amount of adding more of them will
resolve a 5-point difference. What would discriminate is a different shape
entirely: multi-step episodes against a real workspace, where the model must
sequence several tool calls, recover from a failed one, and be graded on the
end state of the filesystem rather than on one response. That is a different
harness, not more tasks, and it is the honest prerequisite for ever settling an
agentic comparison here.

Until then the agentic axis can detect a Coder-Next-sized regression and cannot
detect a subtle difference — which is enough to clear gemma-4-31B of harm, and
not enough to credit it with a win.

---

## 32. gemma-4-31B's context ceiling is 65k, so it is an addition and not a replacement

§31 left long context as the last unmeasured axis, and it was chosen next for a
specific reason: it decides whether gemma **replaces** the shipped 8-bit or is
**added** to it, and that decides whether the lineup still fits.

### It fails above 65k, on memory, with the machine to itself

`bench/longctx_quality.py` at B2's parameters — five depths plus multi-hop,
65k/131k/262k:

```
 65536   6/6 PASS   all depths + multi-hop, 65,215 verified prompt tokens
131072   FAIL       peak ~98.49 GB = weights 23.05 + KV 20.76 + transient 54.6
262144   FAIL       peak ~118.41 GB, KV+SDPA 95.33 GB, cap 102.14 GB
```

**The killer is the single-chunk prefill transient (~54.6 GB), not the KV.** At
131k the KV is a modest 20.76 GB; the attention workspace for one prefill chunk
is two and a half times that. The shipped 8-bit serves 131k routinely and was
verified to 261,826 tokens (B2), so this is a property of gemma-4's attention in
this runtime, not of the machine.

Ruled out first, because two confounds would each have produced this result:

- **The lineup being resident.** First attempt failed all 15 retrievals with the
  lineup up. Re-run with gemma alone (pool 21.88 GiB) — still fails.
- **The profile declaring more than the request.** Run 1 refused 65k, 131k and
  262k with byte-identical numbers, which proves the metal_cap guard sizes
  against `max_context_window` rather than the actual prompt. So 131k was
  re-tested through `g4-code`, which declares exactly 131072. Still fails.

**65536 is what was verified, not the ceiling.** The true limit is somewhere in
(65536, 131072] and nothing has bisected it. The profiles are set to the verified
figure, because a cap that promises what the guard will refuse is worse than a
conservative one. The `g4-long` verification profile was deleted rather than
lowered, as its own docstring instructed: a `g4-long` serving 65k under a name
promising 262k is the trap §26 was written about.

### Which makes it additive — and the additive lineup works

gemma cannot take `qwen-long`'s work, so the 8-bit stays resident regardless.
That was the branch worth testing, and it passes:

```
lineup 8-bit + oQ4e + Coder-3B + gemma   =  70.53 GiB resident, 4 models
9 alternating 16k calls across three arms:  9/9 served, 0 evictions
warm wall-clock, 16k prompt -> 256 tokens:
    oq-agent   7.3 s      qwen-code  10.9 s      g4-code  17.6 s
```

Adding gemma costs 21.88 GiB and takes the lineup from 47.19 to 70.53 GiB,
leaving ~14 GiB under the dynamic prefill ceiling. That is enough for 16k work
across all four and is **not** enough to also run the 8-bit at 262k while gemma
is loaded — `qwen-long` at full context will require gemma to be evicted, which
oMLX's pool does on its own.

### The complete picture, four axes measured

```
reason        mmlu_pro +9.0 (p=6e-05), gsm8k +3.8 (p=0.0009)      WIN
code          livecodebench +13.6 (p=0.0), mbpp +4.8 (p=0.003)    WIN
agentic       no regression; 2-0 on attempts, p=0.50              CLEARED
long context  fails above 65k; 8-bit keeps qwen-long              LOSS
speed         0.54x decode; 17.6 s vs 10.9 s on a 16k call        LOSS
memory        additive, 70.53 GiB lineup, coexists and serves     OK
```

So it is not a replacement for the shipped 8-bit under any reading — the 8-bit
holds long context on its own. What it is, is a **quality tier for
short-context, latency-insensitive work**, which is a narrower claim than §30
looked like it was heading toward and is the one the evidence actually supports.

The roles that fit that description are `plan` (architecture and reasoning,
rarely latency-critical, rarely above 65k) and arguably `build`. `build` is the
harder call: +13.6 livecodebench is the largest quality gain available here, and
against it sit a 65k context ceiling on whole-repo work and 1.6x the wall-clock
on every call. That is a workload judgement, not a measurement, and it is
recorded as one.

---

## 33. Wiring `plan`, and why gemma's context ceiling is probabilistic rather than a number

§32 set gemma-4-31B's cap at the verified 65,536 and left the true limit
unbisected in (65536, 131072]. That mattered for one decision only — whether
`build`, which works on whole repositories, could move — so it was worth
finding. `bench/ctx_bisect.py` bisects on the prefill guard, which is
deterministic, so four probes settle it.

```
 98304 -> ADMIT (98,215 actual)      122880 -> ADMIT (121,177)
114688 -> ADMIT (112,755)            126976 -> ADMIT (124,938)
                                     131072 -> REFUSE
```

So the guard admits ~127k, nearly twice §32's verified figure. But **admitting
is not attending**, and it is also not *reliably* admitting:

```
retrieval at ~116,746 tokens
  depth 0.95   PASS   (needle recovered exactly)
  depth 0.50   REFUSED by the guard
  depth 0.05   malformed response
```

The model *can* retrieve at 116k — depth 0.95 returned the needle exactly. What
it cannot do is be *admitted* there dependably: the same length passes or is
refused depending on residual KV and memory state, because at ~116k the
predicted peak sits within a few GB of the ceiling. 65,536 was 6/6 in §32;
~116k is 1/3.

**So the usable ceiling is not a number, it is a probability that degrades above
~65k.** The cap stays at 65,536, which is the largest length that has never been
refused. This is the honest answer to the `build` question: gemma cannot hold
whole-repo contexts dependably, and a cap that works two times in three is worse
operationally than a smaller one that always works.

### Two self-inflicted measurement errors, both worth recording

The first bisection run reported retrieval **0/3** and would have concluded
"gemma cannot attend at 116k", which is false. Both causes were mine:

1. The retrieval check set the profile window to `lo + 4096` — a length already
   *known* to be refused — then sized the prompt at the boundary and made it
   longer by inserting the needle. Every probe tipped over the guard. **A
   measurement taken at the exact edge of a cliff measures the cliff.**
2. The probe's own KV was still resident when the next call was made, so the
   guard counted memory that was about to be freed. The model is now unloaded
   and reloaded between the bisection and the retrieval check.

The same residue produced a spurious wiring failure: `bench/verify_wiring.py`
reported `plan` as unreachable when run immediately after a 126k prefill,
because a two-word prompt was refused on memory. It passed before and after.
Sequencing a measurement after a memory-heavy one is itself a confound.

### The wiring

`plan` now runs on `omlx/gemma-4-31B-it-qat-OptiQ-4bit:g4-reason`. It is the one
role the evidence unambiguously supports: reasoning-dominated (+9.0 mmlu_pro,
p = 0.00006), not latency-critical (0.54x decode is invisible on a planning
turn), and rarely above 65k. `build`, `qwen-long` and every other agent are
unchanged.

`bench/verify_wiring.py` checks what B1b found the repo had never checked: that
a served profile is actually reachable, answers, does not leak monologue into
content, and does not declare a context larger than the model can serve. It
caught two of its own false positives first — reasoning profiles return empty
`content` with the text in `reasoning_content`, so a 24-token probe scored both
`plan` and the untouched `speckit` as "does not answer".

Vision was verified rather than inherited: gemma named both colours in a
synthetic two-tone PNG, so the config declares image input truthfully.

---

## 34. The qwen3_5_moe 35B-A3B class: fast, it coexists, and it cannot code

Backlog A9. Two `qwen3_5_moe` 35B-A3B MoEs were fetched to test whether a
~3.4B-active sparse model could take a tier off the dense 27B — gemma-class
quality without gemma's 0.54x decode. `oMLX` ships `qwen3_5_moe.py`, so unlike
Flash-Next (§26) they load on the native runtime with no vendored patch.

    Tiel-Coder-35B-A3B-MLX-oQ4e     mixed-up eff 6.9   20.6 GB resident   no MTP head
    Qwen3.8-35B-A3B-Distill-oQ8     uniform 8-bit      38.6 GB resident   trained MTP head

Both were downloaded classified-first (`bench/quant_id.py`, no weights until the
config confirmed arch + build), and both went through the full D3 gate. **They are
the first candidates since gemma to pass the coexistence check that closed
Flash-Next**: Tiel served a 16k prompt with the pinned lineup resident at pool
69.3 GB, Novaeon at 87.3 GB, both coherent, no eviction. Residency was never the
problem here. Quality was.

### Speed is real, and Novaeon's MTP is genuinely engaged

`bench/moe_decode_ab.py`, 5 repeats, 400 tokens:

| model | decode | note |
|---|---|---|
| Tiel-Coder (no MTP head) | 113.9 tok/s | ~3.3x the dense 27B-8bit's 34 |
| Novaeon, MTP **on** | **150.5** tok/s | trained `nextn` head |
| Novaeon, MTP off | 90.9 tok/s | |

**MTP is worth 1.66x on Novaeon** (delta 59.6 vs noise 29.3), which refutes
CyberTiel's card claim that the head is a no-op on 3B-active MoEs — that holds
for a *grafted* head, not a *trained* one. So on this axis the class delivers
exactly what it advertises: 3-4x the dense tier's decode.

### The toolcall trap: 24/24 that meant nothing

`bench/taskbench.py --only toolcall`, 3 repeats (the one category §31 found still
discriminates; drawio/puml/pycode are saturated): **Tiel 24/24, Novaeon 23/24**.
Tiel even passed `htool-escape`, which Flash-Next failed 3/3 (§27). On this
evidence Tiel looked like a strong agentic coder.

It is not. **`toolcall` measures whether the model emits well-formed tool calls,
not whether it writes correct code**, and the two came apart completely here. A
candidate can format every call perfectly and still not solve the problem the
call is for. taskbench alone would have advanced a model that the code suite then
buried — the concrete cost of §31's saturation.

### Code accuracy, which is the tier's actual job, and it is decisive

`bench/accuracy.py code`, thinking off, deterministic, paired McNemar against the
arms already on disk (Tiel @500, Novaeon @250):

| | humaneval | mbpp | **livecodebench** |
|---|---|---|---|
| **Tiel-Coder** | 82.3 | 73.8 | **24.2** |
| **Novaeon distill** | 90.2 | 77.6 | **41.6** |
| Qwen3.8-27B-8bit (ship) | 93.9 | 80.4 | 59.8 |
| gemma-4-31B | 95.1 | 85.2 | 73.4 |
| Qwen3.8-27B-oQ4e (fast tier) | 94.5 | 78.6 | 54.0 |

**Tiel-Coder loses to all three incumbents, pooled p ≈ 0 in every case** — 261
question-flips to the 8-bit against 31 to Tiel. Its livecodebench 24.2 is below
Coder-Next's 43.2, the score that retired *that* model in §13. The "Coder" name
and the 24/24 toolcall did not survive contact with actual code generation.

**Novaeon is markedly better than Tiel and still not close** — livecodebench 41.6,
losing to the 8-bit pooled p = 0.00003 and to gemma p ≈ 0. As a distill of the
Qwen3.8 family it cannot exceed the 8-bit it is distilled from, and at 8-bit
uniform RTN (not the mixed-up build the "oQ8" name implies) it does not match it.

### Disposition

**Both retired; the lineup is unchanged.** The `qwen3_5_moe` 35B-A3B class buys
3-4x decode at a code-quality cost this stack will not pay: the roles these would
serve (`build`, the fast tier) are exactly the ones whose correctness is not
independently checked, which is where the 8-bit and oQ4e were deliberately kept.

The §14 caveat is acknowledged and does not save Tiel: livecodebench is blind to
the *agentic* SWE-bench ability its card actually claims, so this run does not
falsify that claim. But a 24.2 static-code floor is so far under the lineup that
wiring a real agentic harness to chase it is not worth the GPU time — the same
cost/detectability logic D3 step 2 applies to every candidate.

**Two lessons carried forward.** (1) A coexistence pass is necessary, not
sufficient — Flash-Next failed residency, these failed the axis residency was
gating for. (2) Never advance on `toolcall` alone; it measures call formatting,
and formatting is not correctness.

---

## 35. The prefill guard refused an 18-token prompt: `current` and the transient are stale, not large

opencode surfaced this on 2026-09-22 against `Qwen3.8-27B-8bit`:

```
Prefill context too large for available memory (preflight safety guard,
kv_len=13545, min_chunk=32): predicted peak would require ~101.05 GB
(current 64.64 GB + KV 995.44 MB + min-chunk transient 35.43 GB) but
prefill safety cap is 96.77 GB (90% of metal_cap ceiling 107.52 GB).
```

The message names three remedies — raise `iogpu.wired_limit_mb`, set the tier to
aggressive, compact the context. **All three are beside the point, and the third
cannot work at all.**

### The refusal is size-invariant, which falsifies the advice

`~/.omlx/logs/server.log`, five rejections over ten minutes:

| time | prompt | kv_len | min_chunk | current | KV | transient |
|---|---|---|---|---|---|---|
| 22:16:10 | 13,578 | 13,545 | 32 | 64.64 | 995.44 MB | 35.43 |
| 22:16:23 | 20 | 0 | 19 | 64.64 | 148 MB | 35.43 |
| 22:21:24 | 20 | 0 | 19 | 64.64 | 148 MB | 35.43 |
| 22:25:40 | 13,578 | 13,545 | 32 | 64.64 | 995.44 MB | 35.43 |
| 22:26:25 | 18 | 0 | 17 | 64.64 | 148 MB | 35.43 |
| 22:32:25 | 20 | 0 | 19 | 64.64 | 148 MB | 35.43 |

**An 18-token prompt was refused on memory.** Only the KV column tracks the
request; it is ~1 GB at 13.5k, exactly §18's ~45 KB/token + 0.42 GB. Compacting
the context can only ever return that ~1 GB against a 4.28 GB shortfall, so
"reduce context length" is unactionable here — and this repo's own §33 already
recorded a two-word prompt being refused after a 126k prefill, which is the same
bug seen from the other end and was misread there as residual KV.

`current` and `transient` are **byte-identical across all six**, spanning a
3.05 GB unload (`freed=3.05GB ... active_memory: 48.92GB (settled)` at 22:25:09),
a 3.10 GB load, and a *successful* 70,028-token prefill on the same model at
22:29:22. Values that survive all three are not measurements.

### Where the two frozen numbers come from

Read from `/Applications/oMLX.app/Contents/Resources/omlx`:

- **`current`** — `Scheduler._current_usage_bytes(refresh_mlx_active=False)`
  (scheduler.py:4427). Its docstring is explicit: "Event-loop callers such as
  early preflight use the cached executor sample". The preflight gate runs on the
  event loop, so it reads `_last_mlx_active_memory_bytes`, which is only rewritten
  by a scheduler step on the MLX thread. No step runs while every request is
  rejected, so the sample never moves.
- **`transient`** — `_predicted_chunk_transient` (scheduler.py:3853) returns
  `max(base_prediction, static_per_token * n * 1.3 + recent_reclaim)`.
  `recent_reclaim_bytes` is memory a preceding preflight LRU eviction released,
  charged back on the theory it will be re-allocated. It is the only
  size-invariant term, which is why 35.43 GB is identical at `min_chunk=32` and
  `min_chunk=17`. It cannot be the observed-max term: that is clamped at
  `_OBSERVED_MAX_CLAMP_BYTES = 4 GiB` (prefill_transient_tracker.py:34).
  `recent_reclaim_bytes` is zeroed only by `PrefillTransientTracker.update()`,
  i.e. on completion of a prefill chunk.

**So it is a deadlock, not a shortage.** A preflight eviction frees ~35 GB,
books it as a predicted re-allocation, and that charge is cleared only by a
prefill that the charge itself forbids. `Running preflight LRU eviction for
request preflight` precedes every one of the six rejections.

### What clears it

Unload and reload the affected model — it rebuilds the Scheduler, so both the
cached sample and the tracker start empty:

```
unload Qwen3.8-27B-8bit   0.6 s
load                      7.3 s
15-token prompt      ADMITTED  0.8 s      <- the shape refused at 22:32
18,416-token prompt  ADMITTED  24.0 s     <- 768 tok/s, the healthy rate
```

Zero rejections since. A server restart works too; nothing else measured here
does. Note what does **not** clear it: a successful large prefill on the same
model. The 70,028-token probe at 22:29:22 went through (199.6 s, 350 tok/s —
depressed by 5.5 GB of swap) and the very next small request was still refused
at 22:32:25, because that probe entered through a path that bypassed the frozen
preflight gate rather than refreshing it.

Raising `iogpu.wired_limit_mb` or the tier would also have papered over it by
lifting the cap above the phantom 101.05 GB. Both were declined as the fix: the
arithmetic being defended against is fiction, and permanently widening a safety
margin to accommodate a stale reading trades a recoverable 400 for the Metal OOM
crash the guard exists to prevent. Tier fractions, for the record
(`process_memory_enforcer.py:_PREFILL_ABORT_MARGIN`): safe 0.90, **balanced
0.90**, aggressive 0.95, custom 0.95. §18 and §32 both quote 102.14 GB as the
operative ceiling, which is 0.95 x 107.52 — the aggressive/custom figure, not
balanced's 96.77. Those sections were measured under a different tier setting
than the one shipping today.

### `ttl_seconds` is inert on a pinned model

§26 called the unset per-model TTL "the cheapest lever, and it is unset". It is
cheaper than that: on this lineup it does nothing. `engine_pool.py:3120` skips
`entry.is_pinned` before it ever reads `settings.ttl_seconds`. Measured:
`Qwen2.5-Coder-3B-8bit`, `ttl_seconds=60`, pinned, zero traffic, still resident
at t+240 s.

TTLs are now set — Coder-3B 600 s, oQ4e 1800 s, 8-bit 3600 s — and every one of
them is a no-op until the model it is on is unpinned. Unpinning is a routing
decision, not a memory setting (§26): it elects the eviction victim. Left as is.

### Carried forward

- **Read the log, not the 400.** The `admission terms:` line
  (scheduler.py:4116) breaks the bound into `predicted_transient` /
  `observed_max_bytes` / `ane_prefill_transient_bytes`. It only fires on the
  *mid-prefill* path; the preflight path that produced these six rejections
  prints no such breakdown, which is why the terms had to be re-derived from
  source here.
- **`bench/memory_probe.py` cannot parse this message.** Its regex wants
  `ceiling is ([\d.]+) GB`; the current format says `ceiling 107.52 GB`. It has
  been silently unable to read a refusal since the message changed.
- **A repeated guard refusal at a small prompt means reload the model.** It does
  not mean the lineup is too big. That distinction is worth a doctor check.

---

## 36. The 2026-09-30 refusal was pinning, not memory: models unpinned, replayed, guard shim withdrawn

opencode surfaced this on 2026-09-30 20:45:59 against `Qwen3.8-27B-oQ4e-mtp`:

```
Prefill would require ~82.66 GB peak (current 52.33 GB + KV+SDPA 30.32 GB) but
dynamic ceiling is 63.52 GB ... static cap is 122.00 GB but only 14.53 GB is
reclaimable right now
```

### What the log says

The 8-bit model had just finished a 34,323-token turn. Within a second the
footprint fell 96.8 → 52.3 GB, the ceiling followed it to 66.9 GB, and the oQ4e
request needed 30.32 GB against ~11.2 GB of headroom. The guard did try the
right remedy, twice:

```
[prefill-eviction] ... action=release_ane outcome=insufficient_headroom
  model_memory=48.65GB predicted=30.32GB target=63.52GB evicted=0
No idle model evicted for request ...; scheduler will fall back to throttling
```

`evicted=0` with two 27B models resident and one of them idle: the idle one,
`Qwen3.8-27B-8bit`, was **pinned**, and the LRU victim search skips
`is_pinned` (still true in 0.7.0). Evicting it frees ~28.8 GB, which puts the
request at ~53.8 GB against 63.52 GB. It would have fit. §35's "Left as is" on
pinning is reversed here: a pin does not just elect the eviction victim (§26),
it removes the only remedy the prefill guard has.

### Change (2026-10-03, oMLX 0.7.0)

All three pins removed (`Qwen3.8-27B-8bit`, `Qwen3.8-27B-oQ4e-mtp`,
`Qwen2.5-Coder-3B-8bit`) via `PUT /admin/api/models/{id}/settings
{"is_pinned": false}`. Every model now loads on request and unloads after its
TTL. The TTLs §35 set are live, and Coder-3B unloaded on its own at 07:59:01.

### Replay (`bench/replay_prefill_eviction.py`, through LiteLLM :4000)

| run | sequence | result |
|---|---|---|
| natural | 30,068-token 8-bit turn, then a fresh 117,800-token oQ4e request | 200, no headroom shortfall, no eviction needed |
| `--forced` | custom ceiling 56.78 GiB (soft 51.1, hard 55.1) with both 27Bs resident, then the same oQ4e request | 8-bit evicted, request completed |

The forced run's log is the proof the natural run could not give:

```
Evicting idle model 'Qwen3.8-27B-8bit' for prefill headroom on
  'Qwen3.8-27B-oQ4e-mtp' (request=preflight, projected=57.02GB > target=53.94GB)
[prefill-eviction] ... action=evict_model outcome=headroom_available evicted=1
Chat completion: model=Qwen3.8-27B-oQ4e-mtp ... prompt: 117801, finish_reason=stop
```

Why the natural run had room: 0.7.0 reserved **+7.08 GB** for 117,800 fresh
tokens (16 full-attention layers, ~64 KiB/token of KV). rc1 charged 30.32 GB for
a request of similar size. The ceiling read 91.5 GB rather than 63.52 GB.

One side effect of the forced run: the llm-router canary reloaded the 8-bit
model mid-prefill. Under a 56.78 GiB ceiling that throttled the oQ4e prefill to
32-token chunks until soft pressure evicted the 8-bit again. This is an
artifact of the artificial ceiling, but it is what alternating 27B traffic looks
like when memory is genuinely tight.

### Withdrawn: feature 003 (guard-400 mediation)

The loopback shim on :4001 and the banner watcher translated a refusal that
the server avoids by itself once nothing is pinned. Spec, code, tests and
fixtures are deleted. No client ever pointed at :4001.

### Routing: all traffic goes through LiteLLM

opencode's `omlx` provider pointed straight at oMLX on :8000, so every opencode
agent bypassed LiteLLM. It now uses `http://127.0.0.1:4000/v1` with
`LITELLM_LOCAL_KEY`. LiteLLM serves the same eight model names, so no agent
definitions changed. The llm-router on Proxmox already reaches oMLX only via
this LiteLLM.

### Carried forward

- **Do not pin.** If a refusal recurs, read `[prefill-eviction] ... evicted=`
  first. `evicted=0` while an idle model is resident means something is pinned.
- **Model-split cost is unmeasured.** With nothing pinned, alternating build
  (8-bit) and agent (oQ4e) traffic can evict and reload a 27B model. Measure
  reload time before deciding whether to consolidate.

---

## 37. Thermal emergencies: the Mac went to sleep mid-inference, eight times

On 2026-10-10 the Mac ended up in a thermal-emergency loop. At 18:09 it was
forced off with the power button, and the kernel booted again at 18:26:07. It
left no panic report. `pmset -g log` shows **eight** incidents since
2026-10-03, and they all follow one sequence.

### The sequence

1. **The Mac enters Idle Sleep or Clamshell Sleep while oMLX is still
   decoding.** An agent loop sends requests through the API, and macOS does
   not treat those as user activity. oMLX holds no `PreventSystemSleep`
   assertion while it decodes. So once the display has slept, the 15-minute AC
   `sleep` timer runs out mid-generation.
2. **Inference continues anyway.** On 2026-10-10 the 8-bit model completed a
   turn every 1–3 minutes from 17:52:35 ("Idle Sleep") to 18:08:55. Prompts
   grew from 70,968 to 90,468 tokens and every turn ended in
   `finish_reason=tool_calls`. The log stops mid-prefill at 18:08:55.
3. **Wake-on-network keeps it going.** Every wake reads
   `DarkWake ... E_RX_IP_PACKET`. With `womp 1` on AC, each incoming request
   wakes the machine into DarkWake, where it keeps serving.
4. **The SMC raises a thermal emergency and powerd forces sleep. The next
   packet wakes it again.** `Dark Wake Count in this sleep cycle: 133`. Starting
   at 13:17 the same day, there were 226 thermal events in five hours.

| incident | entered via | oMLX completions in the 30 min before |
|---|---|---|
| 2026-10-03 21:51 | Idle → Maintenance Sleep | yes, every ~5 min |
| 2026-10-04 11:27 | — | yes, continuous |
| 2026-10-05 11:10–11:22 | **Clamshell Sleep, on battery at 47%** | yes |
| 2026-10-07 04:49–06:05 | Idle Sleep (overnight run) | yes, continuous |
| 2026-10-08 20:49–21:16 | **Clamshell Sleep**, AC | yes |
| 2026-10-09 17:05–17:51 | Idle Sleep | yes |
| 2026-10-10 13:17–13:25 | Idle Sleep | yes, 2 per 5 min (canary cadence) |
| 2026-10-10 17:53–18:09 | Idle Sleep → forced power-off | yes, agentic loop at 70–90k ctx |

Each incident begins seconds to minutes after a sleep entry, and in every one
oMLX was serving at that moment. The machine was not running hot while awake.
Sleeping with GPU work still in flight is what triggered the emergencies.

### Why sleep was on at all

When the AC sleep setting was checked after the incident it read **15**, with
display sleep at 10. `/Library/Preferences/com.apple.PowerManagement.plist`
was last written at **13:16 on 2026-10-10**, one minute before that day's
first incident. The setting was believed to be `0`. The values 15/10 are
exactly what the CIS Level 2 benchmark requires on Apple silicon, and this Mac
runs EY's Intune CIS profiles. There is no MDM energy-saver payload, and
Intune does not log script contents, so the evidence connects a revert to that
timestamp but does not prove Intune caused it. Treat AC sleep as a setting
**that can revert without anyone touching it**. Since §24, this is the expected
failure mode: something configured that silently stops being in effect.

### Attempts

| # | date | change | outcome |
|---|---|---|---|
| 1 | before 2026-10-10 | `pmset -c sleep 0` (believed set) | found at 15 after the 18:09 incident; reverted or never applied |
| 2 | 2026-10-10 19:53 | `sudo pmset -c sleep 0 womp 0` | **reverted** 2026-10-11 13:16:54: AC `sleep` back to 15, `womp` stayed 0. The plist was written at 13:16 on both days, the timer went back to exactly the CIS value, and an Intune script ended at 13:16:49.98 (pid 44039, exit 0). That is consistent with an Intune CIS remediation that enforces only the sleep timer, but not proven, because Intune does not log script contents. A global setting does not hold on this Mac |
| 3 | 2026-10-11 19:19 | `proxy/inference_awake.py` as LaunchAgent `$LAUNCHD_PREFIX.inference-awake`: polls oMLX `/api/status` every 5 s and holds `caffeinate -i -s` while `active + waiting + models_loading > 0`, releasing 180 s after the last busy poll | live-verified: the assertion is held from model load through generation and released after the linger. An idle Mac still sleeps per policy, so this does not fight the MDM. Not covered: Clamshell Sleep. Doctor `host` layer now checks that this agent is running instead of `sleep=0` (fault-injected) |
| 4 | 2026-11-10 08:59 | §43: `inference_awake` also holds while on AC with the default route inside `HOME_LAN_SUBNET`, regardless of traffic; the busy rule stays as the fallback off the home LAN | holding; the owner accepts an always-awake Mac on AC at home. 30-minute idle check pending |

### Gaps no setting closes

- **Clamshell Sleep overrides `sleep 0`.** The 2026-10-05 and 2026-10-08
  incidents both began with the lid closed, and the first was on battery.
  `doctor.py` now checks the lid state and the power source. It warns and
  blocks nothing.
- **The 2026-10-10 17:00 agent loop had no end condition apart from the
  model.** It ran for over an hour with growing context. The source client is
  unknown: LiteLLM was not running after the reboot, so its logs were gone.

### Carried forward

- `bench/doctor.py` has a `host` layer: AC sleep is 0, AC womp is 0, the Mac
  is on AC, the lid is open, and there was no thermal event in 24h. Run it
  before any long or unattended job.
- A thermal-emergency loop **looks like a hang, not a crash**. Find it with
  `pmset -g log | rg Thermal`. `pmset -g therm` reports nothing, because it
  covers the CPU power status, not SMC sleep emergencies.
- Attempt 2 reverted, so the fix now comes from a running process rather than
  global config (attempt 3). It holds the assertion only during inference, not
  whenever oMLX runs, so the CIS sleep policy still applies to an idle Mac.

---

## 38. Ordered LLM work: neither gateway queues across models, so a 150-line proxy does

The goal: one inference request at a time across the whole machine, requests
for the resident model grouped together, models never pinned, and a 429 when a
request waits too long. Three candidates were checked against their source,
not just their docs.

### What exists

| | queues? | across models? | finding |
|---|---|---|---|
| **oMLX 0.7.0** | yes, FCFS per engine (`scheduler.py:2042`), 503 at `max(max_num_seqs*4, 32)` | **no** | A busy engine cannot be evicted (`in_use`), so a request for another model loads beside it and **both decode at once**. With no room it raises `InsufficientMemoryError` and does not wait. |
| **LiteLLM 1.100.1 (running)** | `max_parallel_requests` queued | no, per deployment | Before 1.101 the slot was released before a stream finished. |
| **LiteLLM ≥ 1.103 (latest 1.105.0)** | **no**: "reject with 429 when a deployment's max_parallel_requests slots are all in use" | no | Upgrading *removes* the implicit queue. The beta `/queue/chat/completions` scheduler keys its heap by `model_name` (`scheduler.py:45`) and only gates when no deployment is healthy. 1.104 "group-scoped priority routing" is routing, not queueing. |
| **Bifrost (transports v2.2.6)** | yes, a per-provider buffered channel, blocking by default | yes, if every model sits under one provider | **For streams the worker is released when the response headers arrive.** `requestWorker` hands the stream channel to the caller and loops, while the body is read in a goroutine (`providers/openai/openai.go:1376`). oMLX sends headers in about 0.1 s, so `concurrency: 1` serialises nothing that streams, and opencode always streams. |
| llama-swap | FIFO scheduler with swap groups | yes | Owns one process per model; oMLX is one process for all of them. Per-model `concurrencyLimit` returns 429 rather than queueing. |

### What was built: `proxy/llm_queue.py`

A stdlib asyncio proxy for `client -> LiteLLM :4000 -> llm_queue :8001 -> oMLX :8000`.
It holds one global slot **until the last byte of the response is relayed**
(the streaming gap that Bifrost has), groups by base model id (the `:profile`
suffix is stripped), and gives the slot to the model with the oldest waiting
request after `--max-streak` (4) consecutive grants. It returns 429 +
`Retry-After` when the queue is full or a request has waited `--max-wait`
(600 s). It never loads, unloads or pins anything; oMLX's LRU and TTLs still do.

Tests: `tests/test_llm_queue.py`, 15 cases (scheduler policy plus HTTP against
a fake streaming upstream). Fault injection: a gate that admits everything
fails the serialisation test (`3 != 1 overlapping generations`).

Live, against oMLX, six streaming requests arriving A,B,A,B,A,B 0.1 s apart
(A = oQ4e, B = Coder-3B, 48 tokens each):

| path | order run | overlapping | model switches | wall |
|---|---|---|---|---|
| direct :8000 | all six at once | **yes**, both models decoding together | — | 7.5 s |
| via :8001 | A,A,A,B,B,B | no | 1 | 7.4 s |

The same wall time at this size: batching bought nothing that the grouping
did not give back.

**LiteLLM will not cool down on the queue's 429.** For a single-deployment
group, the 429 branch is skipped. The remaining trigger is 100% failures at ≥
`SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD` (1000/min). With `num_retries: 0`
the 429 goes straight to the caller.

### Not yet done (deliberately)

The proxy is **not in the live path**. Wiring it means changing
`OMLX_BASE_URL` to `http://host.docker.internal:8001/v1` in
`proxy/docker-compose.yml` and running the proxy as a LaunchAgent. Open
questions before that: how opencode and the llm-router canary handle a 429
(retry with backoff, or fail the turn); whether 600 s suits a 3-minute
agentic turn sitting behind a long batch job; and the extra cost of
`Connection: close` per request (not measured).

### Soak setup and client 429 behaviour (2026-10-11)

**Running:** the LaunchAgent `$LAUNCHD_PREFIX.llm-queue` (`proxy/launchd/`) serves
127.0.0.1:8001. LiteLLM still points at :8000. Events go to
`~/Library/Logs/llm_queue/events.jsonl`, one line per gated request with
`model, outcome, status, waited_s, held_s, depth`. The running log is
`~/Library/Logs/llm_queue/llm_queue.log`. The repeat live run under launchd
was again A,A,A,B,B,B with no overlap.

**Monitoring:** `GET :8001/metrics` serves Prometheus text:
`llm_queue_depth`, `llm_queue_busy`, `llm_queue_running{model}`,
`llm_queue_oldest_wait_seconds`, `llm_queue_switches_total`,
`llm_queue_requests_total{model,outcome}`, the histogram
`llm_queue_wait_seconds{model}` and `llm_queue_held_seconds{model}`. Every
relayed response carries `X-LLM-Queue-Wait-Ms` / `X-LLM-Queue-Depth`. LiteLLM
keeps upstream headers as `llm_provider-*` in
`hidden_params.additional_headers` of its logging payload (checked in source,
not yet observed end to end). Neither oMLX nor LiteLLM has an endpoint that
accepts logs. The homelab has Prometheus/Grafana/Alertmanager on `monitoring`
(`<monitoring-host>`) and no Loki, so metrics are the path. `--metrics-listen` adds a
listener that serves only metrics, for a LAN scrape.

**`doctor.py` has a `queue` layer.** It checks that the queue is reachable,
that the LiteLLM container's `OMLX_BASE_URL` matches the compose file (it
reports SOAK or LIVE), and, in LIVE mode only, that a request through LiteLLM
increments the queue's grant count. Fault-injected: when the queue port is
down, the check fails.

**opencode 1.18.20 on a 429**, tested with a fake server that always returns 429
and `Retry-After: 5`: 6 attempts exactly 5 s apart, then the turn fails with
the error message. It honours `Retry-After`. With the defaults
(`--retry-after 30`), a full queue fails a turn after about 2.5 min. A wait
timeout costs up to 6 × (600 + 30) s before the turn fails, so `--max-wait` is
the knob that matters for agents.

**The llm-router canary** (homelab-proxmox `roles/llm_router/templates/canary.sh.j2`,
read, not run): it is hourly, sends `hermes-fast` with `max_tokens: 1`, makes 3
attempts 30 s apart, and on total failure writes
`llm_router_canary_success 0`, which raises the **warning** alert
`LlmRouterCanaryFailing`. Behind the queue it will wait, not fail, unless a
wait exceeds `--max-wait`. Then a busy queue reads as an unhealthy backend. Hermes
(Open WebUI) does not retry 429 and surfaces it to the user.

### Profiles can be separate engines: switching reloads the model, or returns 409 while it is busy

Found while proving the `fast-q` path. `doctor.py`'s `diagram` check failed with
**HTTP 409**: `Model 'Qwen3.8-27B-8bit' is busy; cannot reload runtime settings
variant until active requests finish or are aborted`. oMLX computes an engine
signature from a profile's **load-time** fields (`engine_pool.py:1014`:
`mtp_enabled`, turboquant, `qwen35_ane_prefill_*`, `qwen35_oq_a8_*`, ...). When
a request's profile signature differs from the loaded engine's, oMLX **unloads
and reloads the model** ("Runtime settings variant changed ... unloading
before reload"). If the engine is busy it refuses with 409 instead of waiting.

On the 8-bit model, `reason` is the odd profile out. It carries a full dump of
engine fields (`mtp_enabled: False`, ANE prefill, turboquant, DFlash, oq_a8...)
where `code`, `agent` and `longctx` inherit them. So every switch between the
`reasoner` role and `coder`/`diagram`/agent traffic on the 8-bit is a 28 GB
reload, and a 409 when anything else is decoding. On 2026-10-11 between 18:06
and 18:09 the log shows 3 such reloads and 2 such 409s, with an unidentified
agent loop (70k-token prompts, `tool_calls`) running on the 8-bit at the same
time.

Consequence for the queue: its group key is now the **full** model id
including the profile. The earlier version stripped `:profile` on the
assumption that profiles share an engine, and that is false here. With one
slot globally, the queue never causes the 409 itself. Ordering by variant
keeps the reloads to one per switch.

### Soak wiring (2026-10-11)

- **Queued twins in LiteLLM:** `coder-q`, `reasoner-q`, `fast-q`,
  `diagram-q`, each with the same model and profile as its role, via
  `OMLX_QUEUE_BASE_URL=http://host.docker.internal:8001/v1`. The plain aliases
  are unchanged. Doctor proved `fast-q`: queue granted `0 -> 1`.
- **LAN metrics:** the LaunchAgent now runs under `/usr/bin/python3` (3.9),
  the interpreter the macOS firewall already allows inbound. It serves
  `--metrics-listen 0.0.0.0:9464` (metrics and status only); inference stays
  on 127.0.0.1:8001. Checked from the LAN IP: `:9464/metrics` 200, `:8001`
  unreachable. The suite passes on 3.9 too.
- **Homelab scrape:** deployed 2026-10-11 from branch `llm-queue-scrape`
  (commit `eec8d0a`, Promote run 38155315630, Apply run 38155558034 with the
  override that monitoring always needs, see homelab 072). In live Prometheus,
  target `llm-mac` is `up` and both rules are `ok/inactive`; 32 targets, 31
  up, and the other one is nextcloud-exporter at `unknown` after the restart.
  The branch is not merged. A default-empty `prometheus_external_scrape_targets` hook in
  `prometheus.yml.j2` (it renders identically without the variable), job
  `llm-queue` -> `<mac-lan-ip>:9464` labelled `instance=llm-mac`, and two
  warning rules in the llm-router contract, `LlmQueueWaitTooLong` (oldest
  wait > 300 s for 5 m) and `LlmQueueRejecting` (any 429 in 15 m). Both pass
  `promtool check rules`. There is deliberately no `up == 0` alert: the Mac is a
  laptop.

### The 8-bit `reason` profile: the drift was on the base model (fixed 2026-10-11)

Of the 37 engine fields stored in `reason`, exactly one differed from the base
model: `qwen35_ane_prefill_enabled`, `False` in the profile and **`True` on
the base**. §3 rejected ANE prefill (GPU-only 855.6 t/s against 799.9 for the
best ANE split), and the shipped `bench/set_variant.py` variant `mtp` sets it
`False`. So `reason` held the intended value and the **base had drifted**,
costing about 7% of prefill on `code`/`agent`/`longctx` and splitting the
engine in two. `reason`'s `updated_at` was 2026-10-03 07:58 (the oMLX 0.7.0
day). The base flip cannot be dated: the logs from that day have rotated.

**It was detectable and went unrun.** `profiles/apply.py --verify-only`
already fails a profile with `has_engine_fields` ("HAS ENGINE FIELDS (forces
reload on switch)"), and the doctor's engine layer calls it. The doctor runs
recorded on 2026-10-11 covered other layers only. Nothing checked the base
model's variant.

**Fix (applied 18:55, rollback snapshot
`results/omlx_8bit_snapshot_20261011-185450.json`):**
1. Base `qwen35_ane_prefill_enabled=False`. oMLX's settings PUT saw the
   load-signature change and auto-unloaded (`requires_reload: true`,
   `auto_unloaded: true`; the model was idle and no request was cut off).
2. `python3 profiles/apply.py` rewrote all four profiles from `definitions.py`.
   `reason` now has 11 keys and `has_engine_fields: false`, and all 4/4 verify.
3. `doctor.py` engine layer: a new check "8-bit base engine variant is the
   shipped one" compares the base against `set_variant.py`'s `mtp`
   (`SHIPPED_VARIANT`). Fault-injected: set to `ane`, it fails with the diff.

**Verified:** one load at 18:55:29, then `coder, reasoner, coder, reasoner`
through LiteLLM with **no** "Runtime settings variant changed" and no 409
(5.8 / 4.0 / 0.3 / 4.2 s). `reasoner` still returns `reasoning_content`;
`coder` does not.

### Live (2026-10-11 ~19:40)

`OMLX_BASE_URL` now points at `:8001`, so every LiteLLM chat model, including
the role aliases and the `model:profile` names opencode uses, goes through
llm_queue. `embed`/`rerank` moved to `OMLX_DIRECT_BASE_URL` (`:8000`), because
they are small calls that would stall Hermes retrieval behind a multi-minute
agent turn, and Hermes does not retry a 429. Verified: doctor `queue` layer is
LIVE (plain `fast` granted `0 -> 1`), 11/11 proxy and queue checks pass, and
embed (1024 dims) and rerank (0.922 vs 0.0) work with the queue grant count
unchanged. Rollback: set `OMLX_BASE_URL` back to `:8000` and run
`docker compose up -d`.

Known side effect: the homelab canary (3 attempts, 30 s curl timeout) will
fail whenever an agent turn holds the slot for longer than its retry window,
raising the warning `LlmRouterCanaryFailing`. Nothing is broken when that
happens; the backend is busy.

### Homelab canary, and the key the homelab cannot use (2026-10-11)

- **Canary waits out the queue:** homelab `30a4cf9` on branch
  `llm-canary-waits-out-queue` sets a per-attempt curl timeout of 660 s (past
  the queue's 600 s) and derives `TimeoutStartSec` (2100 s) from attempts,
  timeout and delay. Deployed: Promote 38161815416, Apply 38162081870. Note:
  the **"LAB" apply ran against `<llm-router-prod>`, the production llm-router**
  (homelab 067, LAB and PROD share an address space), so Prod 2 reported
  `changed=0`. For llm-router, Prod 1 is not a dry run.
- **The canary has been failing for another reason:** the Mac LiteLLM key
  `homelab-lxc-064-llm-router-v2` has `blocked = true`. Its last success was
  2026-10-10 13:37:48 UTC and the first "Key is blocked" 13:42:57 UTC; since
  then about 38 requests an hour have failed. That covers the router's health
  checks, the canary, and **all Hermes chat and retrieval**. The LiteLLM audit
  log is empty, so who blocked it and why is unknown. It was ~2 h after the
  first 2026-10-10 thermal incident, and might have been a deliberate
  load-shed. **Unblocked 2026-10-11 ~18:16 UTC** (`/key/unblock`, by hashed
  token). Router traffic succeeds again from 18:20:24 UTC (`reasoner`,
  `coder`), now through the queue. PR #235 merged (`0331de8`).

### Soak closed: the queued twins retired (2026-10-18)

The soak ended the first way the C3 note in `litellm-config.yaml` allowed:
`OMLX_BASE_URL` moved to `:8001`, so the `*-q` twins duplicated their plain
aliases byte for byte. Removed: `coder-q`, `reasoner-q`, `fast-q`,
`diagram-q` and `OMLX_QUEUE_BASE_URL`. The doctor's queue check now proves the
path with plain `fast` only, and reports BYPASSED rather than SOAK after a
rollback. The rollback itself is unchanged.

LiteLLM spend logs at removal: `coder-q` had 505 calls (438 from the local
key, 10-11 and 10-12; 67 from the homelab gateway key on 10-18, a client
on the owner's Linux laptop, repointed to `coder` the same day). `fast-q` had 1, `reasoner-q` and
`diagram-q` none. The same cleanup removed `diagram` (same model and profile
as `coder`; 6 calls in the 20 days before) and the OptiQ 27B arms (§29).

---

## 39. The agent loops were greedy decoding: oMLX's vlm_mtp path ignores the sampler

The repeated-tool-call loops looked like a new failure after the queue went
live (§38). They are not, and the queue is not involved. **oMLX 0.7.0 decodes
the 8-bit model greedily whenever a request takes the `vlm_mtp` speculative
path. Temperature, `top_p` and `seed` are ignored.** Greedy decoding over a
long agent context that returns the same tool output every turn re-emits the
same tool call, exactly what Qwen warns about.

### Evidence

| request (8-bit, one open-ended prompt) | decode path | distinct |
|---|---|---|
| `:qwen-code` ×5, direct :8000 / queue :8001 / LiteLLM `coder-q` | `vlm_mtp` | **1/5 each** |
| `:qwen-code`, `seed` 1-4 | `vlm_mtp` | **1/4** |
| `:qwen-code` (temp 0.7) vs `:qwen-agent` (temp 0.3) | `vlm_mtp` | **byte-identical** |
| `:qwen-code` + `repetition_penalty: 1.01` (forces the skip) | BatchGenerator | 4/4 |
| `:qwen-reason` (thinking budget forces the skip) | BatchGenerator | 4/4 |
| oQ4e `:oq-agent` (Lightning MTP, a different implementation) | MTP | 4/4 |

The sampler oMLX builds (`_build_sampler_and_processors`) carries the
profile's temperature, and the non-MTP path given the same request samples.
The loss happens inside the `vlm_mtp` route (`scheduler._route_to_vlm_mtp`
into mlx-vlm `speculative/mtp._mtp_rounds`). The exact line was not isolated.
This is an upstream bug.

### The loops predate the queue

Runs of identical 8-bit turns (same output length, same prompt growth) in the
logs. Every window ran 100% on `vlm_mtp` (decodes started / skipped):

| window | identical turns | `vlm_mtp` |
|---|---|---|
| 10-06 21:38 → 10-07 00:06 | ~400 | 544 / 0 |
| 10-07 03:28 → 04:01 | 159 | 166 / 0 |
| 10-07 13:24 → 13:33 | 63 | — |
| 10-11 12:06 → 12:39 (before llm_queue existed) | 144 | 153 / 0 |
| 10-11 21:52 → 22:22 | 49 | yes |
| 10-12 06:34 → 06:55 | 44+ | yes |

The first two windows overlap the 10-06/07 thermal incidents (§37): runaway
greedy loops were likely part of the heat. The loops looked new on 10-11
because the tax-free work moved from `reasoner` (thinking budget, so
`vlm_mtp` skipped) to `coder` / `coder-q` (thinking off, so `vlm_mtp`).

### Fix (2026-10-12 07:10)

- **8-bit base switched to `set_variant plain`** (no `vlm_mtp`). Rollback
  snapshot: `results/omlx_8bit_snapshot_20261012-071055.json`. All 4 profiles
  still verify.
- **Verified:** `qwen-code` gives 5/5 distinct on all three paths (direct,
  queue, LiteLLM `coder-q`) and `qwen-agent` 4/4. Decode is about 16.7 tok/s,
  down from about 30 (§7's MTP win is given up until upstream is fixed).
- **Doctor:** an engine check, "profile samples: <profile>" (4 identical
  requests, at least 2 distinct). Run **before** the fix it failed on
  `qwen-code` and `qwen-agent` (1/4) and passed oQ4e, so it caught the real
  bug, not a simulated one. `SHIPPED_VARIANT = "plain"`, and the 8-bit MTP
  speed floor is removed. That floor was already failing (16.9 tok/s),
  because its probe targets the base model, whose thinking budget makes oMLX
  skip `vlm_mtp`. The decode-speed probe had been measuring the wrong path.

### What this means for earlier numbers

Every 8-bit `code`/`agent` result taken with `vlm_mtp` on was **effectively
greedy**, so it does not represent the profile's sampling policy. This applies
to throughput and quality figures since §7 that ran thinking-off profiles
through MTP. `reason` results are unaffected. Sections cited for routing
decisions (§14, §19) should be re-checked against sampled decoding before
their deltas are relied on.

### Correction to §38

§38 said the 8-bit "now decodes at 22-25 tok/s with MTP" and called that a
speed change with no effect on output. That was wrong: those requests were
greedy.

## 40. The gemma round, part 1: gemma decodes as fast as the 8-bit, and retrieves at 131k

Backlog A10 steps 0 and 1, 2026-10-19, in an exclusive window (Hermes
`scout-assess` paused). Engine: **oMLX 0.7.1rc1**, mlx_vlm 0.7.8. Two of
today's crashes may be specific to that release candidate (see below).

### Step 0: §30's speed objection is dead

`bench/throughput.py`, same harness, `gen_short` guard on, 128 tokens
generated, neither model on an MTP path (`results/tp_a10_*.json`):

| prompt | 8-bit `plain` decode | gemma-31B QAT decode | ratio | 8-bit prefill | gemma prefill |
|---|---|---|---|---|---|
| 1k | 17.9 | 20.6 | **1.15x** | 803 | 630 |
| 4k | 17.8 | 19.9 | **1.12x** | 917 | 627 |
| 16k | 17.2 | 16.2 | **0.94x** | 780 | 591 |

§30's "0.54x the shipped 8-bit" compared against the 8-bit on `vlm_mtp`,
which §39 showed was greedy. Against the 8-bit as it actually ships since
2026-10-12, gemma decodes at about parity. It prefills at about 0.75x. The
doctor's "profile samples" check gives 4/4 distinct on `g4-code`, `g4-agent`
and `g4-reason`, so the gemma profiles sample (no §39 bug).

### Step 1: what the prefill guard admits

`bench/ctx_bisect.py`, `g4code`'s window raised to each probe length:

| `scheduler.chunked_prefill` | admitted up to | refused at |
|---|---|---|
| off (shipped) | 126,976 | 131,072 |
| on | 151,552 | 154,624 |

The guard was deterministic both times, unlike §33's "116k admitted 1 time
in 3" on 0.7.0. Backlog A10 named "a smaller prefill chunk" as the lever.
oMLX exposes no separate chunk size; the lever is the **global**
`chunked_prefill`, which changes every model's prefill. Its effect on the
other models was not measured.

Both bisect runs record "retrieval 0/3". That is wrong: all six requests
errored because oMLX had crashed. `ctx_bisect.py` now reports errors as
inconclusive, and the result JSONs carry a note.

### Retrieval: admitting is attending, up to 131k

`bench/longctx_quality.py`: one haystack per length, needles at five
depths, plus one multi-hop question (find two numbers far apart and add
them). It never unloads the model, which avoided the crash below.

| length | chunked prefill | retrieval | multi-hop (expected → got) | per question |
|---|---|---|---|---|
| 98,304 | on | 5/5 | 128302 → 128202 | 5 s (prefix cache) |
| 98,304 | off | 5/5 | 128302 → 128202 | 5 s (prefix cache) |
| 122,880 | off | 5/5 | 87759 → 87309 | ~8 min |
| 131,072 | on | 5/5 | 103674 → 103674 | ~8–10 min |
| 147,456 | on | 1/5 | refused | ~11.5 min; 4 refused |

- **Every needle the guard admitted was found, up to 147k.** §32's "65k
  ceiling" was a guard limit, not an attention limit.
- **Multi-hop misses look like arithmetic errors, not retrieval misses.**
  Three of four answers were within 0.5% of the right sum. That is one
  question per length, so it is a hint, not a measurement.
- **Chunking does not change the answers below ~127k.** Both settings gave
  byte-identical answers at 98k.
- **147k is limited by memory that is not handed back.** After the one
  admitted 147k prefill, the process footprint was 93.6 GB while MLX's
  active memory was 21.9 GB (the model alone). The guard counts the footprint
  as `current` (§35), so the next four requests were refused (needed 117.9 GB
  against a 110.4 GB limit). In practice 147k works once after a fresh load.
- **Past ~100k every question paid a full prefill.** The log says, for
  example, the stored sequence "shares the first 130,730 of 130,742 comparable
  tokens" and still "re-prefills 130749 of 130749". The SSD cache was at its
  100 GB cap (`ssd_cache_max_size`), with 99.7 GB of it other models' blocks.
  So the likely cause is that a 120k+ sequence cannot be kept. At 98k reuse
  worked (97,280 cached). Confirmed by the test below.

### oMLX 0.7.1rc1 crashes on teardown after a long request

Twice, unloading gemma after a request of 118k–150k tokens took the whole
server down:

- 11:37 `teardown exceeded 120s; exiting process so the supervisor can restart`
- 12:21 `SSD cache writer survived engine teardown; exiting process ...`

The supervisor did not restart it; the owner restarted oMLX from the menu bar
both times. The first crash also left `g4code`'s window raised, which
`profiles/apply.py --set gemma4` repairs. Avoid model unloads after 100k+
requests on this build; `longctx_quality.py` avoided them and did not crash.
Not reproduced on 0.7.0, which was not available to compare.

### The SSD cache cap was the cause: 300 GB makes 122k reusable

Same 122,880-token run, chunked prefill off, after raising
`ssd_cache_max_size` from 100 GB to 300 GB (1.1 TB free;
`results/a10_g4_longctx_ssd300.json`):

| question | 100 GB cap | 300 GB cap |
|---|---|---|
| first (cold prefill) | 490 s | 441 s |
| repeats (4 retrieval + multi-hop) | 461–544 s each, 0 cached | **3–19 s each, 121,856+ cached** |
| retrieval | 5/5 | 5/5, same answers |

The cache manager logged `max_size=300.00 GB` on the next load, so the
setting took effect without a restart. **The cap stays at 300 GB.**
A 120k+ context now costs one ~7.5-minute prefill and then seconds per
question, as long as the same prefix is resent.

### Decision: record only, cap stays at 65,536

Owner's decision, 2026-10-19. Retrieval supports 122,880 with today's
settings and 131,072 with `chunked_prefill` on. At the time, every question
cost 8–10 minutes, so a 120k+ context could only be used once.
The cap was to be re-decided after the cache test.

**Re-decided the same day: the cap is 122,880** (owner). It needs no other
setting change, retrieval was verified there, and with the 300 GB SSD cache a
repeat question costs seconds. 131,072 is not taken because it needs the
global `chunked_prefill`, whose effect on the other models is unmeasured.
Applied to `profiles/gemma4.py` (`VERIFIED_CONTEXT`), the LiteLLM
`max_input_tokens` for the three gemma entries, `verify_wiring.py`, and
opencode's `g4-reason` limit.

---

## 41. The gemma round, part 2: gemma-26B-A4B takes `fast`, not `coder`

Backlog A10 steps 2–4, 2026-10-19 to 10-20, exclusive windows (Hermes
`scout-assess` paused). Engine oMLX 0.7.1rc1, as in §40. Candidate:
`gemma-4-26B-A4B-it-oQ6e-mtp`, a gemma-4 mixture-of-experts (~4B active),
mixed 6-bit, MTP head in the checkpoint. Profiles in `profiles/gemma4moe.py`.

### Step 2: gate, sampler, speed

- **D3 gate PASS** (`results/a10_gate_g4moe.json`): 22.37 GiB resident, loads in
  25 s and serves an 18k prompt with the 8-bit, oQ4e and gemma-31B resident.
- **The sampler is honoured on its MTP path** (the §39 risk): the same prompt four
  times gives 3/4 distinct on `g4m-agent` (temperature 0.3) and 4/4 on `g4m-code`.
- **Speed against oQ4e**, both on MTP, `bench/throughput.py`, 128 generated
  (`results/tp_a10_*_mtp.json`):

| prompt | oQ4e decode | MoE decode | ratio | oQ4e prefill | MoE prefill | ratio |
|---|---|---|---|---|---|---|
| 1k | 61.5 | 207.8 | 3.38x | 859 | 3,347 | 3.90x |
| 4k | 62.8 | 97.8 | 1.56x | 972 | 3,864 | 3.98x |
| 16k | 77.8 | 92.0 | 1.18x | 812 | 3,556 | 4.38x |

- **Concurrency**, `bench/concurrency.py` scaling, ~1k-token prompts, 200 tokens
  (`results/a10d3_conc_*.json`). At 8 in flight the MoE delivers 98 t/s aggregate
  with a 7.7 s median latency; oQ4e gives 27 t/s and 31.9 s. The MoE's
  single-request row (37 s) was a cold load and is not a measurement.

### oMLX 0.7.1rc1 changed livecodebench under the stored results

The MoE scored 91.0 on livecodebench, out of line with every other model here.
The installed harness (dated 2026-10-15) now prompts the 216 *functional*
problems of the 500 differently: "Implement the function… do not read from
stdin", plus the signature. It also grades them through a function harness. The
284 stdin problems are prompted exactly as before. So the MoE had answered an
easier form of 216 questions than every baseline.

`bench/regrade.py` re-scores every stored answer with the installed graders, under
oMLX's own interpreter. Questions whose stored prompt differs from today's are
dropped instead of re-scored. Over about 6,000 stored answers the grader changes
flipped **one** verdict (one 8-bit gsm8k answer). Everything else
is a fair comparison as stored. Only the 216 functional livecodebench problems
were not, and the step 3 pre-sort leaves them out.

**Lesson:** an oMLX upgrade can change a benchmark's prompt, not only its
grader. A result JSON keeps the prompt it was asked (`question`), so this is
checkable. `regrade.py` checks it.

### Step 3: accuracy, paired by question (deterministic, n=500 per suite)

| MoE vs | code (948, livecodebench's 216 dropped) | reason (mmlu_pro + gsm8k, 1,000) |
|---|---|---|
| oQ4e (`fast`) | **88.2 vs 81.5**, flips 91/28, p < 0.00001 | **83.2 vs 76.9**, 111/48, p < 0.00001 |
| 8-bit (`coder`) | **88.2 vs 83.0**, 76/27, p < 0.00001 | **83.2 vs 78.9**, 99/56, p = 0.0007 |
| gemma-31B | 88.2 vs 87.6, 37/31, p = 0.54 | 83.2 vs 85.2, 48/68, p = 0.077 |

Night 2 then put the incumbents on today's livecodebench, all 500 problems:

| | livecodebench, current harness | vs MoE 91.0 |
|---|---|---|
| oQ4e | 81.4 | flips 13/61, p < 0.00001 |
| gemma-31B | 90.8 | 17/18, p = 1.0 |

mathqa was left out (§29). The D5 check found zero empty answers on any MoE suite
(oQ4e had 8 on livecodebench and 3 on gsm8k), so nothing was scored down for
truncation.

### Context: retrieval to 131k, the guard admits 258k

- `longctx_quality.py` on `g4m-agent` (`results/a10_g4moe_longctx.json`): retrieval
  5/5 at 65,536 and at 131,072. Cold prefill 29 s and 79 s; gemma-31B takes about
  7.5 minutes at 122k.
- One miss: the **multi-hop** question at 131k (answered 103638, expected 103674).
  oQ4e passes the same haystack, multi-hop included
  (`results/a10d3_oq4e_longctx.json`). So this is the model, not the question.
- `ctx_bisect.py` (`results/a10d3_g4moe_bisect.json`), chunked prefill off: the
  guard admits up to 258,048 and refuses at 262,144. Retrieval is 3/3 at 248,704.
- The cap is set at the `fast` slot's declared **131,072**, not at the admitted
  ceiling. Nothing routes longer prompts to `fast`, and the multi-hop miss is
  the first sign of degradation.

### Agent tasks: tool use perfect, return-type contracts loose

`bench/taskbench.py`, each profile's own sampling, 5 repeats, 42 judged tasks
(two C4 tasks inconclusive because they need the network):

| arm | attempts passed | tool calls and chains |
|---|---|---|
| `fast` (oQ4e `oq-agent`) | 219/220 (100%) | 100% |
| MoE `g4m-agent` | 191/220 (87%) | 100% |
| `coder` (8-bit `qwen-code`) | 210/220 (95%) | 4 wrong-argument failures |
| gemma-31B `g4-code` | 209/220 (95%) | 100% |
| MoE `g4m-code` | 194/220 (88%) | 100% |

- Two repeats (night 2) gave 76/88 against 87/88 and could not separate a weaker
  model from sampling noise. Five can.
- Per attempt, the MoE trails `fast` at p = 0.00004 and gemma-31B at p = 0.0003.
  Against `coder` it is p = 0.077.
- Per task none of these is significant: 42 tasks need about 6 one-way flips,
  and there are 2–3.

The MoE's misses are four tasks, the same ones nearly every attempt:

| task | MoE | what it did |
|---|---|---|
| `py-diff` | 0/5, both profiles | `chunk(xs, n)` "splitting a list into lists": returns a **generator** (`yield xs[i:i+n]`). Chunks right, contract wrong |
| `hpy-intervals` | 0/5 agent, 1/5 code | merges correctly, returns **tuples** where lists were asked |
| `cpuml-multi` | 0/5 | several diagrams in one answer: the renderer finds no diagram |
| `cdio-grid` | 1/5 agent, 3/5 code | draw.io with duplicate XML attributes |

oQ4e, the 8-bit and gemma-31B pass `py-diff` 5/5. It is a habit of loosening
the requested return type, not a failure of logic. Because it repeats on both
profiles, more sampling will not remove it.

### Decision (owner, 2026-10-20)

- **`fast` → `gemma-4-26B-A4B-it-oQ6e-mtp:g4m-agent`.** The slot's work is
  summary, compaction, titles and explore: tool calls and reading long context.
  There the MoE is perfect on tool use, better on every public suite, about 4x on
  prefill and 3.6x on throughput under load. Wired:
  - the LiteLLM `fast` alias;
  - opencode's `small_model` and the `explore`, `general`, `title`, `summary` and
    `compaction` agents (they named the oQ4e id, not the alias);
  - `verify_wiring.py` (`SERVABLE` 131,072).

  Hermes' `hermes-fast` reaches the Mac through `fast`, so it moves too.
- **`coder` stays on the 8-bit.** The MoE beats it on the public suites but
  trails it, and gemma-31B, on the task-shaped contracts that `build` depends
  on. The open `coder` question is gemma-31B against the 8-bit (A10 step 4).
- **What would reverse `fast`:** the return-type habit showing up in `general`.
  That is the one fast-slot agent that writes code. The cheap fallback is that
  one agent back on `oq-agent`. oQ4e stays loaded and configured.

## 42. Flint: both builds pass the gate; thinking cannot be switched off; neither beats the lineup at code

**Status: measured, livecodebench only.** Both builds trail every lineup model
on livecodebench 500 (see the last subsection). Source: the model-scout tick of
2026-11-06, which reported three `promising` families. Engine oMLX 0.7.3rc1.
Candidates: `flint-mixed-3-4bit` and `flint-oQ8e`, Recursive's flint, a
39.8B mixture-of-experts with about 2.5B active per token.

### Leaderboard first (D3 step 1)

`omlx.ai/benchmarks/intelligence`, page 1 per model, read 2026-11-06:

| model | livecodebench | other |
|---|---|---|
| `flint-oQ8e` | 76.0, 77.0 (n=100 each) | none |
| `flint-mixed-3-4bit` | 70.0 (n=100) | MMLU 80.2 / 83.0, MathQA 88.0, MBPP 69 / 79 |
| `MiniCPM-V-4.7-35B-A3B-OptiQ-4bit-REAP-19B` | none | MMLU 60.3, TruthfulQA 69.7 |

MiniCPM was dropped: no code score, and its MMLU trails flint-mixed by 20 points.
The run settings D3 asks about (`enable_thinking`, sampling, token cap) are not
shown, so these are unvetted.

**Correction made the same day.** A first reading put flint-oQ8e about 16 points
above the 8-bit's 59.8. That 59.8 is from the harness before 0.7.1rc1 (§41), so
the comparison is invalid. On the current harness `fast` scores 91.0, gemma-31B
90.8 and oQ4e 81.4. flint's 70–77 sits below all three, if the leaderboard runs
used the current harness, which is not known.

### Gate (D3 steps 2–4)

| run | verdict | resident | pool | result |
|---|---|---|---|---|
| flint-mixed, beside the lineup | PASS | +17.44 GiB | 69.89 GiB | `results/gate_flint_mixed_3_4bit.json` |
| flint-oQ8e, beside the lineup | reject | +41.34 GiB | 93.78 GiB | `results/gate_flint_oq8e.json` |
| flint-oQ8e, `--replaces` the 8-bit | PASS | +41.34 GiB | 64.93 GiB | `results/gate_flint_oq8e_replaces.json` |

- The beside-the-lineup reject is narrow. Serving pushed the process to 91.6 GB
  against a 91.5 GB soft limit and oMLX evicted the 0.6 GB embedder. The 8-bit
  and `fast` stayed.
- The scout classes flint-oQ8e as "replaces quality", so the beside test asked a
  question nobody proposed. `candidate_gate.py --replaces` (added for this) gates
  it in the 8-bit's slot: 12.5 GiB more than today's pool, with ~26 GB of headroom
  to the soft limit.
- Every gate call returned empty content at 256 tokens. That is thinking, not a
  fault: a short call put 51 of 54 tokens in `reasoning_content`.

### Thinking has no switch and no budget

`bench/flint_thinking_probe.py` on flint-mixed, three short prompts per arm, all
15 answers correct (`results/flint_thinking_probe.json`). Thinking tokens:

| arm | arith | code | logic |
|---|---|---|---|
| bare call | 51 | 135 | 110 |
| profile `enable_thinking: false` | 45 | 156 | 63 |
| request `chat_template_kwargs` off | 48 | 251 | 57 |
| profile thinking budget 64 | 40 | **251** | 76 |
| system prompt "do not think" | 25 | 180 | 35 |

The vendor's serving notes (`RecursiveSI/flint`, `sglang/README.md`) confirm it:
the model decides per turn whether to reason, "there is no switch or budget",
and `enable_thinking` in `chat_template_kwargs` has no effect. The chat template
has no thinking variable; both builds ship the same file. oMLX's thinking budget
is not enforced for flint either.

What follows from that:

- flint cannot match the `coder` or `long` profiles (thinking off). Any accuracy
  comparison with the 8-bit is flint as shipped against the 8-bit as configured.
- Nothing bounds its thinking except `max_tokens`, which truncates the answer too.
- The vendor's numbers on hard problems: GPQA-Diamond median 4.3K reasoning
  tokens, p95 33K, about 5% over 32K. The MLX card says "often 10–30K".
  The 25–251 above are trivial prompts and say nothing about real work.

### Serving requirements from the cards

- Sampling 1.0 / 0.95 / 20; greedy is not validated. oMLX already applies these
  from `generation_config.json`.
- `max_tokens` of at least 32,768 for hard problems; evaluated with up to 81,920.
- `reasoning_content` goes back on assistant messages in later turns. Content
  must be a string. `tools` go with every request; tool calls use flint's own
  XML format.

These are a contract with every client behind a LiteLLM role, not with one
harness. Whether LiteLLM passes `reasoning_content` back to oMLX in multi-turn
traffic is not checked.

### Open before an accuracy run

- **The harness caps flint below the vendor's budget.** oMLX's livecodebench asks
  for 16,384 tokens, and `--thinking` keeps that inside [8,192, 32,768]
  (`omlx/eval/base.py`), so flint runs at 16K against a 32K recommendation.
  Truncations must be counted, not read as wrong answers.
- **The 8-bit has no current-harness livecodebench.** The 284 stdin problems are
  prompted as before (§41), so flint can be paired against the stored 8-bit
  answers on those without a 6.2 h re-run. The full 500 compares with `fast`,
  gemma-31B and oQ4e on the current harness.

### Timing sample: 16 livecodebench questions

`flint-mixed-3-4bit`, `--thinking --sampling model_settings`, batch 8, 16 questions
(under the upload threshold; `results/acc_flint_mixed_lcb_eta16.json`):

- 15/16 correct. n=16 says nothing about rank; it is a rate measurement.
- 385.7 s, so 24.1 s per question at batch 8. The 8-bit took 44.5 s on the old
  harness without thinking.
- Completion tokens from 468 to 16,384, median about 6,000. The one wrong answer
  is the one that hit the 16,384 cap (`finish_reason: length`): the harness
  cap costs flint answers, as expected above.

### livecodebench 500, both builds

`bench/flint_lcb.sh`, 2026-11-06, oMLX 0.7.3rc1, `--thinking --sampling
model_settings`, batch 8, current harness. flint-mixed ran beside the lineup;
flint-oQ8e ran in the 8-bit's slot, as gated.

| build | score | stdin 284 | functional 216 | hit the 16K cap | wrong and capped | wall time |
|---|---|---|---|---|---|---|
| flint-mixed-3-4bit | 72.4 (362) | 194 | 168 | 132 | 126 of 138 | 5.0 h |
| flint-oQ8e | 73.0 (365) | 200 | 165 | 131 | 125 of 135 | 5.8 h |

Results: `results/acc_flint_mixed_lcb500.json`, `results/acc_flint_oq8e_lcb500.json`.

Paired (McNemar, exact):

| flint build | against | n | flint vs other | flips (flint only / other only) | p |
|---|---|---|---|---|---|
| oQ8e | flint-mixed | 500 | 73.0 vs 72.4 | 27 / 24 | 0.78 |
| mixed | `fast` (gemma-26B-A4B) | 500 | 72.4 vs 91.0 | 6 / 99 | 8e-23 |
| oQ8e | `fast` (gemma-26B-A4B) | 500 | 73.0 vs 91.0 | 7 / 97 | 2e-21 |
| mixed | gemma-31B | 500 | 72.4 vs 90.8 | 7 / 99 | 6e-22 |
| oQ8e | gemma-31B | 500 | 73.0 vs 90.8 | 6 / 95 | 1e-21 |
| mixed | oQ4e | 500 | 72.4 vs 81.4 | 28 / 73 | 9e-06 |
| oQ8e | oQ4e | 500 | 73.0 vs 81.4 | 30 / 72 | 4e-05 |
| mixed | 8-bit, as shipped (`acc_ship_code`) | 284 stdin | 68.3 vs 81.3 | 16 / 53 | 9e-06 |
| oQ8e | 8-bit, as shipped (`acc_ship_code`) | 284 stdin | 70.4 vs 81.3 | 13 / 44 | 5e-05 |

What this says:

- The two builds do not differ (p 0.78). The 8-bit weights buy nothing measurable
  here and cost 24 GiB more resident (gate table above).
- Both lose to every lineup model by 8–19 points, all at p below 1e-4.
- The 16K cap explains most of the gap, so it is a fact about flint under this
  harness, and it holds for real clients too: 109 problems hit the cap on both
  builds, and 91% of the wrong answers are truncations. A client with
  `max_tokens` below 32K meets the same limit (vendor recommendation above).
  Whether flint at 32K would close the gap is open; at a median of 8–9K
  completion tokens and p90 at the cap, a 32K run would take an estimated 6 h or more per
  build.
- Not measured: general, reasoning and safety suites, taskbench, and the
  `reasoning_content` round trip through LiteLLM.

Run notes:

- During flint-oQ8e's first 167 questions the homelab gateway's health probes
  (`max_tokens=1` every 5 min on `coder` and `reasoner`) reloaded the 8-bit 21
  times. Each reload evicted flint, so that stretch ran slower. The answers do
  not depend on residency, so the score is assumed unaffected. The gateway was
  stopped for the rest of the run.
- After phase B the script's restore step could not reload the 8-bit: at
  21:33:03 the machine's managed patch tool began installing oMLX 0.7.4.dev1
  and stopped the server; the install finished at 21:38:03. The update came
  after the run, not during it: flint-oQ8e's last answer and unload were at
  21:32:12, and the server log shows one server process from 2026-11-05 08:28
  until 21:32, so both builds ran on 0.7.3rc1. The tool had deferred the
  update three times since 2026-11-05, the deferral limit; its record marks
  the 21:33 install user-initiated.

### Re-check on oMLX 0.7.4.dev1

The managed update above replaced the engine after the run. On 2026-11-06,
after the update, this checked whether the flint numbers still describe the
new version:

| check | 0.7.3rc1 | 0.7.4.dev1 | result |
|---|---|---|---|
| gate, flint-mixed beside the lineup | PASS, 17.44 GiB, pool 69.89 | PASS, 17.44 GiB, pool 69.89 | `results/gate_flint_mixed_3_4bit_074.json` |
| gate, flint-oQ8e `--replaces` the 8-bit | PASS, 41.34 GiB, pool 64.93 | PASS, 41.34 GiB, pool 64.93 | `results/gate_flint_oq8e_replaces_074.json` |
| livecodebench prompts, 500 problems | as run | 500 of 500 identical | rebuilt with the new `format_prompt` |
| livecodebench grading of the stored answers | 362 and 365 | 362 and 365, 1,000 of 1,000 agree | re-graded with the new `extract_answer` and `check_answer` |
| livecodebench answer cap | 16,384 | 16,384 | `get_max_tokens`; thinking clamp still [8,192, 32,768] |
| thinking probe, 15 calls | all correct | all correct; budget 64 still not enforced (169 tokens) | `results/flint_thinking_probe_074.json` |

- Gate call times match within noise. flint-oQ8e's first call took 9.7 s against
  3.8 s in the morning's `--replaces` gate. The morning gate followed the
  beside-the-lineup gate, whose cold first call took 10.8 s, so its prompt was
  probably cached (assumed).
- Thinking-token counts moved both ways, by up to 4x on these trivial prompts.
  This is sampling at temperature 1.0 on 15 single calls, and says nothing
  about livecodebench lengths.
- Not checked: generation speed and answer lengths on real problems. Only
  another accuracy run measures those.

So the harness is unchanged and the results carry over: a new flint run on
0.7.4.dev1 compares with the two above. The re-check found no evidence that
the update changed what the model generates, but it did not test that.

Decision: neither flint build goes into a role on this evidence. Status stays
open until someone decides whether a 32K run is worth its cost.

---

## 43. A broken stack looked like a sleeping Mac: one supervisor, an explicit keep-awake, per-piece health

### What happened

The Mac rebooted at 18:47 on 2026-11-09. At login (18:59) oMLX, `llm_queue`,
the TLS terminator and `inference_awake` came back. The `litellm` and
`litellm-postgres` containers did not: both stayed `Exited (0)` from the
shutdown, although they have `restart: unless-stopped` and Docker Desktop was
running. Nothing listened on `:4000` for over 13 hours, and nothing notified.

The failure hid itself:

1. Every homelab gateway request failed with `OpenAIException - Connection
   error` (HTTP 500), so no request reached oMLX.
2. `inference_awake` held its assertion only while oMLX was busy (§37,
   attempt 3), so it never took a hold. `pmset -g log` shows Maintenance Sleep
   about once a minute.
3. The gateway canary recorded `backend_reachable=0`, which is the "Mac asleep"
   case and by design does not notify.

Before the reboot `llm_queue.log` shows 37 grants an hour through the night.
Gateway probe traffic had been what kept the Mac awake: a 180 s linger against
a 300 s probe interval, which held in practice but not by design.

Why Docker did not restart the containers is **open**. Docker Desktop has
`AutoStart: false` and `useResourceSaver: true` and starts as a Login Item.
The reboots on 2026-11-07 and 2026-11-08 recovered.

### The faults

| fault | change |
|---|---|
| launchd, a Login Item and Docker's restart policy each owned part of the chain; nothing checked the whole after login | `proxy/stack_supervisor.py`, LaunchAgent `$LAUNCHD_PREFIX.stack-supervisor` |
| staying awake depended on the stack being healthy | `inference_awake` holds on AC at home regardless of traffic |
| health was checked per piece; the homelab scraped only `llm_queue`, which cannot see LiteLLM | `local_stack_component_up{component}` on `:9464` |
| the doctor ran only by hand | `$LAUNCHD_PREFIX.doctor-quick` every 6 h, plus once after login |
| LiteLLM was also published on `0.0.0.0:4000` in plain HTTP, a LAN path nothing used | compose binds `127.0.0.1:4000`; the TLS terminator on `:4443` is the LAN path |

### What was built

- **Supervisor.** Every 60 s, `GET :4000/health/liveliness` (2 s timeout). On
  failure it runs `open -ga Docker` if the socket is missing, waits up to 120 s,
  then `docker compose -f proxy/docker-compose.yml up -d` by absolute path. A
  failed `up` backs off 60 s doubling to 10 min; a successful one waits 180 s
  for the healthcheck. oMLX down for more than 5 minutes gets `open -ga oMLX`,
  at most every 10 minutes. It never runs `down`, `restart` or
  `--force-recreate`. Actions go to `stack_supervisor.log` and a JSON state
  file.
- **Keep-awake.** Hold `caffeinate -i -s` while `pmset -g batt` says
  `AC Power` and the default-route interface's IPv4 is inside
  `HOME_LAN_SUBNET` (`.env.local`). Re-evaluated every 5 s poll. The SSID is
  not used because macOS restricts reading it. The Clamshell caveat from §37
  still applies.
- **Gauges** on `llm_queue`'s `:9464`, probed every 10 s in a worker thread so a
  scrape only reads a cache: `local_stack_component_up` for `omlx`
  (`/api/status` with the key), `llm_queue`, `litellm` (`/health/liveliness`)
  and `tls_terminator` (TCP `:4443`), each with a 1 s timeout;
  `local_stack_supervisor_actions_total{action}`,
  `local_stack_supervisor_last_action_timestamp_seconds` and
  `local_stack_supervisor_heartbeat_timestamp_seconds` from the state file;
  `local_doctor_success` and `local_doctor_last_run_timestamp_seconds` from the
  scheduled doctor's JSON.
- **Scheduled doctor.** `doctor.py --quick --out $LLM_LOG_DIR/doctor.json`, so
  the tracked `results/doctor.json` stays a hand-run record. The supervisor
  kicks it once, 5 minutes after LiteLLM and oMLX first both answer. The `host`
  layer gained a check that the supervisor agent is running.

### Measured on 2026-11-10

| check | result |
|---|---|
| `docker stop litellm` at 09:00:01 | supervisor ran `up` at 09:00:11; `:4000` answered 200 at 09:00:27 |
| `local_stack_component_up{component="litellm"}` during the stop | 0 for 4 samples, then 1 |
| `caffeinate` `PreventSystemSleep` during the stop | held at every 5 s sample (on AC at home) |
| that `up` | recreated `litellm` with the new `127.0.0.1:4000` bind; `lsof` shows `127.0.0.1:4000` only |
| from the gateway LXC | `:4443/health/liveliness` 200; `:4000` connection timed out |
| gateway canary run after the change | `llm_router_canary_success{alias="hermes-fast"} 1` |
| doctor-quick under launchd, first run | 22/23: a queue check called bare `docker`, which is not on launchd's PATH. Fixed to an absolute path |
| doctor-quick under launchd, second run | 23/23 in 12 s; `local_doctor_success 1` |

### The homelab alert, deployed and drilled (2026-11-10)

The homelab Prometheus alerts on these gauges (homelab spec 064):
`MacStackComponentDown` fires when a component reads 0 for 10 minutes while
the `:9464` scrape is up, and `MacDoctorFailing` fires on a failed or
8-hour-stale scheduled doctor. Drill, with the supervisor booted out:

| time | event |
|---|---|
| 09:44:25 | `litellm` stopped |
| 09:44:36 | alert pending |
| 09:54:36 | alert firing; received on the phone at 09:54 |
| 09:57:16 | supervisor reloaded; ran `up -d` the same second |
| 09:57:52 | `:4000` 200, alert inactive |

Pending, owner actions: a reboot test (the chain answers and the doctor has
run within 5 minutes of login, with no input), a 30-minute idle on AC at home
with no Sleep entries in `pmset -g log`, then unplugging to see the hold
release.

Open: why Docker's restart policy did not restart the containers on
2026-11-09; and whether the gateway canary should stop reading an unreachable
backend as "asleep" while the `:9464` scrape is up, which needs some days of
data with the new keep-awake first.

### Decisions (owner, 2026-11-10)

- **LiteLLM stays in Docker, supervised by launchd.** Native LiteLLM would
  free the Docker VM (3.6 GB RSS with no containers, 8 GB cap), but Docker
  serves other projects, the compose file's image digest pin matters after the
  1.82.x malware advisory, and Postgres holds the gateway's key. Revisit if the
  oMLX memory-guard 400s persist.
- **The owner accepts that the Mac stays awake on AC at home**, regardless of
  traffic. §37 showed that `pmset -c sleep 0` reverts daily (Intune
  suspected). A process-held assertion is the same mechanism attempt 3 already
  used, held for longer. Off the home LAN or on battery the CIS sleep policy
  applies as before, apart from the busy-oMLX hold.

## 44. Splash, part 1: the 8-bit decodes 3.3–5.2× faster, and sampling survives

oMLX 0.7.4.dev1 can hand a model to an external engine. With the model setting
`external_engine: "splash"` it runs Splash (incoai/splash 1.6.0, a separate
Metal engine with DFlash2 speculative decoding) as a child process and proxies
requests to it. This is the native DFlash path §23 said to wait for. The
drafter is `incoai/Qwen3.8-27B-DFlash2` (BF16, 3.85 GB), registered after an
oMLX restart. `dflash_draft_model` must be set explicitly, or oMLX may pick the
older assembled `Qwen3.8-27B-DFlash2-Q4` from §23.

Every result file now records the engine (`bench/engine_info.py`): `mlx`, or
Splash with its version, drafter, KV format, ANE prefill and whether it was
serving when measured. Files written before this section read as `mlx`. The
baseline is the shipped `plain` variant re-measured on the same oMLX build
(`*_mlx_8bit_plain_074.json`); the Splash runs are `*_splash_8bit.json`.

### Correctness first (`check_*.json`, `doctor_splash_8bit.json`)

| check | Splash |
|---|---|
| doctor smoke | 4/4, 0 reloads; 46k needle found |
| profile samples at the profile temperature | 4/4 distinct |
| client `temperature: 0` override ignored | 4/4 distinct |
| thinking only on `reason` | yes; no `<think>` leaks into content |
| reason budget 8192 | max 8192 reasoning tokens, both runs answered |
| tool calls through the proxy | preserved (`proxy_toolcall_splash_8bit.json`) |

This matters because of §39: a fast path that ignores the sampler is the
failure this repo has already shipped once. Splash honours the profile
sampling.

### Throughput (`tp_*.json`, admin benchmark, `code_python`, 128 generated tokens)

| prompt | decode t/s Splash | decode t/s MLX | ratio | prefill t/s Splash | prefill t/s MLX |
|---|---|---|---|---|---|
| 1k | 55.9 | 16.8 | 3.3× | 1166 | 820 |
| 4k | 62.6 | 16.7 | 3.7× | 1210 | 936 |
| 16k | 83.4 | 16.1 | 5.2× | 1033 | 833 |
| 64k | 58.4 | 14.4 | 4.1× | 772 | 636 |

TTFT at 64k: 84.9 s against 103.1 s. The 64k Splash run stopped at 98 of 128
tokens. Batched at 1k, aggregate decode is 108.1 against 32.3 t/s at batch 2,
and 217.7 against 60.3 at batch 4. Peak memory is 31–35.5 GB against
28.5–33.3 GB; Splash's own budget is 35.73 GB.

Through oMLX with the `agent` profile (`concurrency_*.json`, ~1k-token prompts, 200
tokens) aggregate throughput is 39.5 / 83.8 / 124.9 t/s at 1 / 2 / 4
concurrent requests, against 16.2 / 17.9 / 23.0. This comparison is not
cache-equal: the Splash run hit its prefix cache on every prompt, the MLX run
at n=2 on none. The decode ratio above is the cleaner number. The first Splash
request after a load took about 12 s to start the engine.

Decode speed depends on what the drafter can guess. `code_python` is
favourable content; agent and prose traffic will see less. The `reason`
budget runs decoded at about 59–61 t/s against 17.8 on MLX.

### Caveats, all open

- **Context.** Splash caps this model at 128K (`--max-context 131072`). The
  `qwen-long` profile promises 262k, so Splash cannot serve it as configured.
  *Corrected in §45: the 128K comes from the base model's
  `max_context_window`, not from Splash; at 262144 Splash retrieves 5/5.*
- **KV cache is int8** (`integrations.splash_kv_format`). Accuracy against the
  bf16 KV of the MLX path is unmeasured.
- **Accuracy and long-context retrieval are unmeasured.** Smoke and the 46k
  needle pass; that is not a benchmark score.
- **SSD cache.** Splash keeps its own cache (8.1 GB after this round) with the
  300 GB quota inherited from oMLX.
- **Coexistence** with the other lineup models has not been checked at the
  higher peak memory.

### Decision

None yet. The shipped variant stays `plain` on MLX; `set_variant.py splash`
switches the 8-bit and verifies Splash is serving. Promotion needs the
accuracy suites on Splash, long-context retrieval up to 128K, a coexistence
check, and an answer for `qwen-long`.

## 45. Splash, part 2: the 8-bit scores the same, coexists, and reaches 262k

Round 2 on the 8-bit (`bench/splash_round2.sh`, 2026-11-10, oMLX 0.7.4.dev1,
Splash 1.6.0, drafter `Qwen3.8-27B-DFlash2`) answers the five open caveats of
§44. Deterministic sampling, thinking off, 500 questions per suite, uploaded to
omlx.ai. The MLX control (`*_mlx_8bit_plain_074`) is the shipped `plain`
variant on the same oMLX build.

### Accuracy: no suite moves (`paired_*.json`, exact McNemar, paired by question)

| suites | MLX vs Splash int8 | flips (MLX only / Splash only) | p |
|---|---|---|---|
| reason (mmlu_pro, gsm8k, mathqa; 1,500) | 66.9 vs 67.0 | 12 / 14 | 0.85 |
| general (mmlu, arc, hellaswag, winogrande, truthfulqa; 2,500) | 86.9 vs 87.0 | 4 / 7 | 0.55 |
| safety (safetybench, bbq; 1,000) | 90.5 vs 90.7 | 1 / 3 | 0.63 |
| code, same-prompt questions (948) | 83.0 vs 82.5 | 22 / 17 | 0.52 |

The MLX arm of the first three rows is the stored baseline (`acc_plain_reason`,
`acc_ship_general`, `acc_ship_safety`). The 0.7.4 control on reason agrees with
it (13 / 14 flips, p = 1.0), so the stored files stand in for this build.

Code needs care. Splash's livecodebench reads 82.8 against the stored 59.8,
and that gap is the harness, not the engine: §41 found that 0.7.1rc1 re-prompts
the 216 functional problems. On the 284 stdin problems, whose prompts did not
change, both score 81.3 (14 / 14 flips, p = 1.0). The 82.8 is the 8-bit's first
livecodebench 500 on the current harness, which §42 listed as missing. `fast`
(gemma-26B-A4B) scores 91.0 on the same harness. Results:
`acc_splash_8bit_code.json`, `paired_splash_vs_mlx_code_sameprompt.json`.

KV format does not matter either. Splash with bf16 KV pages against int8 on
reason: 14 / 15 flips, p = 1.0 (`paired_splash_bf16_vs_int8_reason.json`).

Suites finish 3–5× sooner on Splash: reason in 15.5 min against about 45 min
on MLX, code in about 75 min.

### Coexistence (`coexist_*.json`)

All three lineup models loaded, three rounds of 16k prompts to each through its
agent profile. Both engines pass 9/9 calls. With Splash the pool is 79.98 GiB
against 73.1, because oMLX counts Splash at its 35.73 GiB budget and not at the
model's 28.85. Peak system memory was 106.3 GB (99.0 GiB), under the 103 GiB
pool ceiling.

### Prefix cache (`cache_splash_8bit.json`, `cache_mlx_8bit_plain_074.json`)

A shared prefix of about 9,200 tokens (the harness asks for 16,384 and sends
that), six repeats, four unrelated requests of churn, then an
engine reload.

| | cold | repeat | after churn | after reload |
|---|---|---|---|---|
| Splash | 11.0 s | 0.86 s, 100% cached | 0.84 s | 0.82 s, 100% cached |
| MLX | 15.75 s | ~4.5 s, 89% cached | 3.5 s, 100% cached | 3.45 s, 100% cached |

Both caches survive a reload, and a hit costs about 4× less time on Splash.
Splash keeps its own cache. oMLX's cache probe does
not see it ("Scheduler unavailable for loaded model"), so the hit rate comes
from the request's `cached_tokens`.

### Long context (`longctx_*.json`)

Needle retrieval at five depths plus one multi-hop question per length.

| engine | 64k | 128k | 262k |
|---|---|---|---|
| Splash, base `max_context_window` 131072 | 5/5 | 5/5 | |
| Splash, base 262144 (`set_variant.py splash_262k`) | | | 5/5, multi-hop ok |
| MLX `plain` | 5/5 | 5/5 | |

**Correction to §44.** The 128K cap is not Splash's. Splash sizes its KV pool
to the base model's `max_context_window` at load (131072 as shipped), and oMLX
then caps every profile, `qwen-long`'s 262k included, at what Splash planned.
Splash reports the plan in its log ("Ready · … · context 128K"), and
`engine_info.planned_context()` now records it in every result. Raising the
base value to 262144 makes `qwen-long` servable on Splash. The cost is a larger
KV pool held for every profile; that budget was not measured.

### Throughput A/B (`tp_splash_8bit_bf16.json`, `tp_splash_8bit_noane.json`)

| prompt | decode int8 (§44) | decode bf16 | decode ANE off | prefill int8 | prefill bf16 | prefill ANE off |
|---|---|---|---|---|---|---|
| 1k | 55.9 | 51.5 | 59.9 | 1166 | 1139 | 1031 |
| 4k | 62.6 | 59.1 | 57.5 | 1210 | 938 | 844 |
| 16k | 83.4 | 95.9 | 70.9 | 1033 | 890 | 801 |
| 64k | 58.4 | 55.6 | 59.2 | 772 | 702 | 655 |

ANE prefill is worth 8–15% of prefill on Splash; on MLX the auto-tuner
recommended against it. bf16 KV
prefills slower at 4k and above and is not more accurate. Decode varies with
what the drafter guesses; single runs, so differences under about 15% are
noise. The defaults (int8, ANE on) stay.

### Run to run: Splash repeats itself (`paired_splash_repeat_sameprompt.json`)

The int8 reason suite run a second time, same settings, 90 minutes later:
11 of 1,500 answers flipped (4 / 7, p = 0.55), mmlu_pro not at all. That is the
noise floor for every Splash comparison above: 0.7% of answers. MLX has none;
§14 found it bit-exact at temperature 0, so Splash's floor is new. The engine
comparisons flip 0.4–1.7% outside code, and 4.1% on code, where the MLX arm is
from an older build.

### Concurrency, cache-equal (`concurrency_*_{cold,warm}.json`)

`concurrency.py --salt` makes every prompt new for the cold run; the warm run
repeats the same salt. Warm, Splash caches 1,024 tokens of each ~1,050-token
prompt and MLX 1,051. `agent` profile, 200 tokens, aggregate completion t/s:

| concurrent | Splash cold | MLX cold | Splash warm | MLX warm |
|---|---|---|---|---|
| 1 | 36.1 | 14.0 | 35.6 | 16.4 |
| 2 | 32.4 | 18.6 | 81.2 | 24.3 |
| 4 | 42.2 | 26.9 | 128.4 | 45.8 |

Warm, Splash is 2.2–3.3× MLX. Splash's warm column matches §44's
(39.5 / 83.8 / 124.9); §44's MLX column was the colder one.
Cold, the advantage shrinks to 1.6–2.6× and Splash barely scales: four cold
requests finish at 7.7–10.2 s, two at 4.0–4.7 s, so Splash appears to prefill
cold prompts one after another. Single runs per cell.
### Decision

Splash passes every check §44 set: accuracy (within its own run-to-run noise),
coexistence, prefix cache, retrieval to 262k, and the KV and ANE defaults.
Promotion is a separate change with its own doctor run; this section records
that nothing measured stands in the way. Two things to settle when it is
made: the base `max_context_window` for `qwen-long` (262144 holds a larger KV
pool for every profile, unmeasured), and cold concurrent prefill.

## 46. Qwen3.6-35B-A3B: the 27B's accuracy at 2–3.5× its Splash decode, and not `fast`

First measurement of Qwen's own 35B-A3B release here
(`lmstudio-community/Qwen3.6-35B-A3B-MLX-8bit`, `qwen3_5_moe`, 36.9 GiB,
262,144 native context). §34's two 35B-A3B models were third-party fine-tunes
of the same architecture; this is the base. Its config declares MTP layers the
weights do not contain, so there is no MLX speculative decode. On Splash it
drafts with `incoai/Qwen3.6-35B-A3B-DFlash2`. Runs: `bench/q36_round.sh` and
`bench/q36_extras.sh`, 2026-11-10/11, same settings as §45. No profiles exist
for it; every request used the bare id with thinking off.

### Gate (`gate_q36_*.json`)

| engine | beside the full lineup | in `fast`'s slot, 8-bit and gemma-31B resident |
|---|---|---|
| MLX | reject: evicts gemma-26B-A4B | **pass**, pool 87.6 GiB |
| Splash (41.0 GiB budget) | not measured with the 8-bit resident | **reject**: evicts the 8-bit |

`gate_q36_splash_beside.json` and `gate_q36_splash_replaces_fast.json` ran after
a throughput run had unloaded the 8-bit, so they pass without proving anything;
`gate_q36_splash_replaces_fast_full.json` is the valid Splash gate. The gate
answers came back empty at the 256-token cap because the model thinks by
default (`check_q36_8bit_splash.json`: thinking off on request works, sampling
gives 4/4 distinct).

### Throughput (`tp_q36_8bit_{mlx,splash}.json`)

| prompt | decode MLX | decode Splash | prefill MLX | prefill Splash |
|---|---|---|---|---|
| 1k | 99.0 | 195.1 | 4161 | 5374 |
| 4k | 98.6 | 165.5 | 5927 | 6090 |
| 16k | 89.7 | 250.7 | 5399 | 5354 |
| 64k | 75.7 | 114.5 | 3423 | 3215 |

Batch 4 at 1k: 226 against 419 t/s aggregate. Against the dense 8-bit (§44),
MLX decodes 5–6× faster and Splash 2–3.5× faster, and prefill is 4–6.5× faster
on either engine.

### Accuracy (`acc_q36_*.json`, `paired_q36_sameprompt.json`)

| group | Splash | MLX | Splash vs MLX p | vs the 8-bit | vs `fast` (gemma-26B-A4B) |
|---|---|---|---|---|---|
| code (1,164) | 82.3 | 82.0 | 0.77 | 82.3 vs 82.9, p = 0.64 | **82.3 vs 89.7, p = 6e-13** |
| reason (1,500) | 66.9 | 67.3 | 0.35 | 66.9 vs 66.9, p = 1.0 | **78.6 vs 83.2 on mmlu_pro + gsm8k, p = 0.0004** |
| general (2,500) | 87.0 | 87.4 | 0.26 | 87.0 vs 86.9, p = 0.85 | not measured |
| safety (1,000) | 89.7 | 89.7 | 1.0 | 89.7 vs 90.5, p = 0.42 | not measured |

The 8-bit column pairs with the Splash 8-bit for code and the stored MLX 8-bit
otherwise. livecodebench is 80.0 against `fast`'s 91.0 and the 8-bit's 82.8,
all on the current harness. The one suite-level difference to the 8-bit is
arc_challenge, 92.4 against 95.0 (p = 0.02, one of 13 suites tested).

Suite wall times are the shortest measured here: on Splash code 31 min, reason
7 min, general 4 min; on MLX code 57 min, reason 12 min.

### Long context (`longctx_q36_8bit_splash*.json`)

64k and 131k: 10/10. 262k with the base `max_context_window` set to 262144:
5/5, multi-hop correct, 214 s to prefill cold. The first 64k/131k run scored
0/10 because every answer was empty: with a bare id the model thought through
its 64-token budget. `longctx_quality.py` now sends `enable_thinking: false`
for bare ids, and the rerun replaced that file.

### Decision

It does not take `fast`: gemma-26B-A4B beats it on code and reason at
p < 0.001. It matches the 8-bit on all four groups at several times the speed,
which makes it a candidate for the 8-bit's roles instead. That needs what this
round did not measure: a gate in the 8-bit's slot, agentic work (`taskbench`,
an opencode session; §34 showed the toolcall category alone misleads), and
profiles with their own thinking settings. Backlog A12.

## 47. Qwen3.6-35B-A3B in the 8-bit's roles: fits, profiles hold, tool use perfect, diagrams weaker

Backlog A12, `bench/a12_round.sh`, 2026-11-11, oMLX 0.7.4.dev1, MLX unless
stated. Profiles: `profiles/qwen36.py` (`q36-code`, `q36-agent`, `q36-reason`,
`q36-long`), the 8-bit's values one for one, with thinking stated in both the
setting and `chat_template_kwargs` because this template defaults it on.
`q36-code` and `q36-agent` are LiteLLM routes, not behind any alias.

### Gate in the 8-bit's slot (`gate_q36_{mlx,splash}_replaces_8bit.json`)

With gemma-26B-A4B and gemma-31B resident: **pass** on both engines, pool
81.1 GiB on MLX and 85.3 GiB on Splash. With §46 that settles placement: the
8-bit's slot on either engine, `fast`'s slot on MLX only.

### Profiles hold (`check_q36_mlx_profiles.json`)

Client `temperature: 0` ignored (4/4 distinct). No reasoning on code, agent
and long; reasoning on `q36-reason`; every answer correct. The 8,192-token
thinking budget stopped at 8,191 and 8,190 and both runs answered, decoding at
104–105 t/s, against 59–61 for the 8-bit on Splash (§44). Splash: the same
four checks pass (`check_q36_splash_profiles.json`, budget 8,192 of 8,192).

### Long context on MLX (`longctx_q36_mlx_profile.json`, `longctx_q36_mlx_262k.json`)

Through `q36-long`: 64k and 131k 10/10. The bare id at 262k: 5/5, with no
base-context change: Qwen3.6's base value is unset, so the limit is the
checkpoint's own 262,144.
`q36-long` stays at 131,072 until the profile itself is run at 262k.

### taskbench, 5 repeats, each profile's own sampling (`task_a12_*.json`)

| run | engine | attempts passed | toolcall + toolchain | wall time |
|---|---|---|---|---|
| `q36-code` | MLX | 201/220 (91%) | 100% | 8 min |
| `q36-agent` | MLX | 206/220 (94%) | 100% | 8 min |
| `q36-agent` | Splash | 207/220 (94%) | 100% | about 4 min |
| 8-bit `coder` (`qwen-code`), this build | MLX | 209/220 (95%) | 6 failed attempts | 37 min |

Paired per attempt against tonight's `coder`: `q36-code` 10 / 18 (p = 0.18),
`q36-agent` p = 0.68. Per task nothing separates (one discordant task at most).
`q36-agent` on Splash and on MLX: p = 1.0. The 8-bit's control agrees with its
stored run of 2026-10-20 (210/220, zero discordant tasks). Not run: the
8-bit's `qwen-agent` on this build (skipped for time); `q36-agent` was compared
with `coder` instead.

Tool use is perfect: every `toolcall` and `toolchain` attempt passes, where the
8-bit's `coder` has wrong-argument and wrong-second-call failures (6 attempts
tonight, the same tasks as on 2026-10-20). The misses
are diagrams: PlantUML `cpuml-multi` 0/5 on `q36-code` (several diagrams in one
answer, too few found), `cpuml-json` 1/5 and render errors on `puml-seq`,
`puml-c4`, `hpuml-deploy`. And `hpy-intervals` 2/5, a task the 8-bit also
misses once. It does not show gemma-26B-A4B's return-type habit (§41).

### Decision

On everything measured Qwen3.6 is equal to the 8-bit in its roles: public
suites (§46), taskbench within chance, profiles behave, retrieval to 262k, and
it fits the 8-bit's slot on both engines. It differs in kind: perfect tool
calls and chains where the 8-bit drops second calls, weaker PlantUML. It is 4–5×
faster through taskbench, and about 1.8× faster on reasoning tokens than the
8-bit on Splash.

No switch is made here. Two things remain, both supervised: one real opencode
session on `q36-agent` against `coder` (§25's workflow), and a decision on
diagram work, which would stay on the 8-bit or gemma-31B if Qwen3.6 takes
`coder`. Backlog A12.

## 48. Splash ships: the 8-bit's engine, with the KV pool sized for 262k

2026-11-11. The 8-bit base model now carries `set_variant.py`'s
`splash_262k`: `external_engine: splash`, drafter `Qwen3.8-27B-DFlash2` named
explicitly, and base `max_context_window` 262144. That last value settles the
one open question of §45's decision: Splash sizes its KV pool from it, so
`qwen-long` (and the `long` role) reaches 262k. (Only when the load carries
no lower profile cap; corrected below, 2026-11-20.) The cost is Splash's memory
budget, 39.79 GiB against 35.73 at 131072, for every profile. The other open
question, cold concurrent prefill, is accepted: §45 measured Splash ahead of
MLX at every concurrency even cold.

### Checks after the switch (`results/*_splash_8bit_262k*.json`, `doctor_splash_shipped.json`)

| check | result |
|---|---|
| Splash serving, planned context | yes, 262,144; budget 39.79 GiB |
| client `temperature: 0` ignored | 4/4 distinct |
| thinking only on `reason`, no `<think>` in content | yes |
| reason budget 8192 | 8192 and 8191, both answered, 61 t/s |
| coexistence, three lineup models, 3 rounds of 16k each | 9/9, no eviction, pool 84.05 GiB; peak active wired memory 108.1 GB (100.7 GiB), under the 107.97 GiB ceiling oMLX reports |
| 262k needle through `qwen-long`, run straight after | found, 261,805 tokens, 765 s cold |
| full doctor | 29/29 |

The pool is 4.1 GiB above §45's 79.98 because of the larger budget; peak
memory rose from 106.3 GB to 108.1 GB. Whether the other two models
stayed loaded during the 262k needle was not recorded; Splash's KV pool is
reserved up front, so the long prompt does not grow it.

### What changed in the repo

- `bench/doctor.py`: `SHIPPED_VARIANT = "splash_262k"`. The base check now
  compares `max_context_window` as well, and a new behaviour check asks the
  engine itself whether Splash serves the 8-bit with at least 262,144 planned
  (§44: choosing Splash gives no error when it is not running the model).
- The dashboard's quality card names `engine = "splash"`, so its candidate
  row shows the Splash suite runs.

### Rollback

`python3 bench/set_variant.py apply plain` (in-process MLX, base 131072) and
`SHIPPED_VARIANT = "plain"` in `bench/doctor.py`. MLX serves `qwen-long` at
262k with its own profile value, as before §44.

### Correction (2026-11-20, oMLX 0.8.0rc1): a profile's cap sized Splash at 128K

The base value was not enough. oMLX starts Splash with the settings of the
request that loads the model, and for a profile request those are the base
settings with the profile laid over them (`server.py::get_engine` passes the
profile's runtime settings to the pool). `qwen-code`, `qwen-agent` and
`qwen-reason` each set `max_context_window` 131072, so whenever one of them
loaded the 8-bit, Splash got `--max-context 131072` and planned 128K. oMLX
then caps every profile at what Splash planned, `qwen-long` included, and
context is not part of the settings that force a reload, so a later
`qwen-long` request never resized it.

That was the normal case. From 2026-11-13 to 2026-11-18, 9 loads were
triggered by requests after an idle unload or a restart, and all 9 planned
131072. Around each, the queue shows `qwen-code` and `qwen-reason` health
probes, which arrive every 5 minutes. The only 262144 start in that time was
the admin benchmark path, which loads without profile settings. The doctor's
"8-bit served by the shipped engine" check failed from then on, which raised
the `MacDoctorFailing` alert. No real prompt over 131072 was refused: `qwen-long` saw 2 to 5
requests a day, all HTTP 200. oMLX 0.8.0 and `main` size Splash the same way.

Fix: `code`, `agent` and `reason` no longer set `max_context_window`, so they
inherit the base 262144, and their 131072 is enforced by LiteLLM's
`max_input_tokens` on every route to them (`enable_pre_call_checks` is on and
the doctor checks it). `profiles/apply.py --verify-only` now reports a stored
cap the definition leaves out, and a test fails if any profile of a
Splash-served model sets a cap below the shipped context.

| check (2026-11-20) | result |
|---|---|
| unload the 8-bit, reload through LiteLLM `coder` | HTTP 200 in 27 s; Splash `--max-context 262144`, planned 262,144, budget 39.79 GiB |
| 160,007-token prompt to `coder` | HTTP 400 from LiteLLM's pre-call check in 0.1 s, never queued |
| memory after the 262k load, with `gemma-4-26B-A4B-it-oQ6e-mtp` resident | 63.39 GB total |
| quick doctor | 24/24 |

Trade-off: a client that calls oMLX directly, bypassing LiteLLM, can now send
`qwen-code`, `qwen-agent` or `qwen-reason` up to 262,144 tokens. Every client
here goes through LiteLLM.

## 49. Inkling-2-Mini: fits beside the lineup, MTP is exact and costs prefill, retrieves to 262k, and takes no role

First measurement of `mlx-community/Inkling-2-Mini-oQ4e-mtp` (Thinking Machines,
`inkling2_loop`: 26.4B MoE, 3.4B active, middle 12 of 24 layers run three times,
1M context, vision encoder, bundled DSpark MTP draft). oMLX 0.8.3, 2026-11-24,
bare model id, no profiles, MLX engine. Checks only; no accuracy suite ran.
Candidate for `fast` (the agent role) and `coder`, then `long`.

### The board, read first (§28)

Community runs of this checkpoint, 100 questions each: livecodebench 71, 72,
75, 77, 78; mmlu_pro 70, 71; humaneval 92.7 (164); gsm8k 93. The livecodebench
run inspected had thinking on with an 8,192 budget, TurboQuant 8-bit KV and
FP16 activations. The bars here on the current harness: `fast`
(gemma-26B-A4B) livecodebench 91.0, the 8-bit 82.8. ±9 points at n=100, so the
board says a code win over `fast` is unlikely and over the 8-bit unproven.

### Harness: the gate rejected an architecture oMLX loads

`candidate_gate.py` and `model_scout.py export` read supported architectures
from `mlx_lm/models` and `mlx_vlm/models`. oMLX routes `inkling2_loop` through
its own patch (`omlx/patches/inkling2`, remapped to `inkling2`), so the gate
would have stopped at step 1. Both now also read the `*_MODEL_TYPES` sets in
oMLX's `model_discovery.py` (`tests/test_candidate_gate.py`);
`scout/setup.json` gained 20 architectures on re-export, `inkling2_loop`
among them.

### Gate (`gate_inkling_*.json`)

| slot | result |
|---|---|
| beside the core lineup (8-bit, gemma-26B-A4B, embed, rerank) | **pass**: +17.16 GiB, pool 80.55 GiB, 20.8k prompt served twice |
| in `fast`'s slot | **pass**: pool 74.77 GiB |

The first beside-run started with oQ4e also resident (the doctor loads it),
pool 79.99 GiB; loading Inkling evicted oQ4e, embed and rerank, and that file
was overwritten by the core-lineup rerun. 80.55 GiB leaves 10.7 GiB under the
prefill ceiling, half the scout's 20 GiB margin, and it served anyway.

### Sampling and thinking (`check_inkling_probe.json`)

| check | result |
|---|---|
| MTP on, temperature 1.0, 4 runs | 4/4 distinct: the sampler is honoured (§39 does not recur) |
| MTP on, temperature 0, 2 runs | identical |
| temperature 0, MTP on against off | identical text: greedy-exact |
| 17 × 23, every thinking control | ~120 reasoning chars, answer correct |
| code task, default effort (0.9) | 1,314 tokens, 2,461 reasoning chars |
| code task, `reasoning_effort: "none"` or `enable_thinking: false` | 446 tokens, 684 reasoning chars, identical output |

`enable_thinking: false` reaches the template as effort `none`. That cuts the
reasoning about 3× but never removes it, so suites need a cap with room for it.

### Throughput (`tp_inkling_{mtp,plain}.json`, `decode_inkling_mtp_ab.json`)

128-token sweep:

| prompt | decode MTP | decode plain | prefill MTP | prefill plain | `fast` decode / prefill | 8-bit Splash decode / prefill |
|---|---|---|---|---|---|---|
| 1k | 42.1 | 56.4 | 909 | 1,918 | 207.8 / 3,347 | 55.9 / 1,166 |
| 4k | 51.4 | 55.5 | 1,068 | 1,901 | 97.8 / 3,864 | 62.6 / 1,210 |
| 16k | 50.5 | 49.2 | 1,220 | 1,868 | 92.0 / 3,556 | 83.4 / 1,033 |
| 64k | 17.4 | 41.3 | 1,126 | 1,456 | not measured | 58.4 / 772 |
| batch 4 at 1k, aggregate | 97.7 | 102.1 | | | | |

`fast`'s row is from §41's run on an older oMLX. Long generations, cached
prefill, alternating MTP on and off, 2 repeats:

| prompt | tokens | MTP on t/s | MTP off t/s | ratio |
|---|---|---|---|---|
| code task | 1,314 | 78.0, 73.9 | 55.6, 53.0 | 1.40, 1.39 |
| 16k corpus | 4,096 | 54.9, 50.2 | 42.3, 47.2 | 1.30, 1.06 |

MTP pays only on long outputs. It halves prefill at 1k (0.47×, 0.77× at 64k)
and loses on short outputs at long context. That is the opposite of the
gemma and oQ4e MTP heads here, which cost no prefill.

### Long context (`longctx_inkling.json`), added 2026-11-24

MTP off, bare id, answer budget 1,024 (the harness default of 64 would be
spent on the reasoning span). The lineup stayed resident throughout: pool
79.86 GiB afterwards, nothing evicted. Peak memory was not recorded.

| target | prompt tokens | needles | multi-hop | cold prefill |
|---|---|---|---|---|
| 131k | 129,795 | 5/5 | pass | 118.5 s |
| 262k | 260,862 | 5/5 | pass | 426.0 s |

Repeats hit the prefix cache 100% (3–13 s each). For comparison at 262k:
the 8-bit on Splash took 765 s cold through `qwen-long` (§48), and Qwen3.6 on
Splash 214 s (§46). The harness saturates for every model tried at 262k, so
the result shows Inkling is usable to 262k, not that it beats the incumbent.
The one thing only Inkling has is a window past 262k, which no measured client
asks for.
### Decision

No role. For `fast` it is the wrong shape: gemma-26B-A4B decodes 2–4× and
prefills 2–3.5× faster at 1k–16k. For `coder` it is about as fast as the 8-bit
on Splash in 17 GiB instead of 40, and the board puts its code ~8 points below
the 8-bit. Even a tie would leave it behind Qwen3.6, which already ties the
8-bit at 2–3.5× its speed and was not switched (§47). For `long` it retrieves
cleanly to 262k at 1.8× the 8-bit's cold prefill, but Qwen3.6 is 2× faster
again. Left on disk, with no profiles and no route. Backlog A13.

## 50. Inkling-2-Mini on oMLX 0.8.4 and Splash 1.7.3: faster on both engines, still no role

oMLX 0.8.4 (MLX 0.32.5, 2026-11-27) ships fused Metal kernels for
`inkling2_loop` and runs its MTP for concurrent requests. The release notes
claim prefill +51–124% and decode +42–100% on an M5 Ultra. Re-measured here on
the M5 Max with §49's harness, bare id, MLX engine. No accuracy suite: the
checkpoint is unchanged, so §49's code gap stands.

### Throughput (`tp_inkling084_{mtp,plain,mtp_1k,plain_long}.json`)

128-token sweep, 0.8.3 (§49) → 0.8.4:

| prompt | prefill MTP | decode MTP | prefill plain | decode plain |
|---|---|---|---|---|
| 1k | 909 → 1,910–2,653 | 42.1 → 77–78 | 1,918 → 2,588 | 56.4 → 81.3 |
| 4k | 1,068 → 1,935–2,086 | 51.4 → 92–109 | 1,901 → 3,328 | 55.5 → 79.7 |
| 16k | 1,220 → 2,965 | 50.5 → 75.4 | 1,868 → 3,173 | 49.2 → 72.6 |
| 64k | 1,126 → 2,303 | 17.4 → 51.0 | 1,456 → 2,028 | 41.3 → 58.0 |
| 131k | | | not measured → 1,769 | not measured → 45.1 |
| 200k | | | not measured → 1,218 | not measured → 23.4 |
| batch 4 at 1k, aggregate | | 97.7 → 83.7–109.0 | | 102.1 → 142.6 |

The first MTP sweep's 1k row (792 prefill, 40 decode) was a cold-load artefact
and was repeated (`tp_inkling084_mtp_1k.json`). The oMLX benchmark endpoint
accepts no prompt above 200,000 tokens.

Long generations, cached prefill (`decode_inkling084_mtp_ab.json`):

| prompt | tokens | MTP on t/s | MTP off t/s | ratio |
|---|---|---|---|---|
| code task | 1,319 | 96.6, 106.5 | 71.3, 79.9 | 1.35, 1.33 |
| 16k corpus | 4,096 | 70.5, 75.0 | 63.6, 67.2 | 1.11, 1.12 |

The two MTP faults §49 found are gone: prefill no longer halves at 1k, and
decode at 64k no longer collapses (17.4 → 51.0).

### Long context (`longctx_inkling084.json`, `longctx_inkling084_262k_cold.json`)

MTP off, answer budget 1,024, core lineup resident (8-bit, gemma-26B-A4B,
embed, rerank). Retrieval 12/12 at 131k and 262k, multi-hop correct at both.

The rerun with §49's seed was not cold: `longctx_quality.py` builds the same
haystack every time, and oMLX's SSD cache served 260,852 of 260,853 tokens of
the first 262k request. The script now takes `--seed`; with a new seed the first
262k request had 12,288 tokens cached (the shared instruction prefix) and took
**212.7 s**, against 426.0 s on 0.8.3 with the same harness. For comparison:
Qwen3.6 on Splash 214 s (§46), the 8-bit on Splash through `qwen-long` 765 s
(§48). The pool peaked at 79.86 GiB, sampled every 5 s, and nothing was evicted.

### Splash 1.7.3 under the shipped 8-bit (`tp_splash173_8bit*.json`, `doctor_splash173.json`)

Inkling on Splash needs 1.7.3, so Splash went from 1.6.0 to 1.7.3 (brew, with
install cleanup off, so the 1.6.0 cellar is still on disk). The 8-bit reloaded
on 1.7.3 with its shipped `splash_262k` variant and doctor passed 24/24. Against
`tp_splash_8bit.json` (Splash 1.6.0, oMLX 0.7.4.dev1, KV pool for 131k):

| prompt | prefill 1.6.0 → 1.7.3 | decode 1.6.0 → 1.7.3 |
|---|---|---|
| 1k | 1,166 → 1,137–1,170 | 55.9 → 56.6–65.9 |
| 4k | 1,210 → 1,098 | 62.6 → 68.4 |
| 16k | 1,033 → 824 | 83.4 → 60.7 |
| 64k | 772 → 654 | 58.4 → 69.7 |
| batch 2 at 1k, aggregate | | 108.1 → 80.8, 84.2 |
| batch 4 at 1k, aggregate | | 217.7 → 90.7, 98.9 |

Prefill is 3–20% lower and batch decode about half, reproduced once. Three
things changed at once (Splash, oMLX, and §48's 262k KV pool) and no batch
figure exists from after §48, so the cause is open. llm_queue serves one
request at a time (§38), where decode held. Splash 1.7.3 defaults
`--max-concurrent-requests` to 4, and oMLX leaves it unset.

**Correction (2026-11-28, §53):** there was no halving. oMLX 0.8.4 changed its batch
formula; Splash 1.6.0 under 0.8.4 gives the same batch-4 figure (93.9).

### Inkling on Splash (`tp_inkling084_splash.json`, `check_inkling084_splash.json`)

`external_engine: splash`, draft `incoai/Inkling-2-Mini-DFlash2`, MTP off.

| prompt | Inkling Splash prefill / decode | Inkling MLX plain | `fast` (gemma-26B-A4B) on 0.8.4 |
|---|---|---|---|
| 1k | 3,002 / 109.0 | 2,588 / 81.3 | 3,903–4,019 / 164.5–168.5 |
| 4k | 3,289 / 114.2 | 3,328 / 79.7 | 4,079 / 92.5 |
| 16k | 3,106 / 105.2 | 3,173 / 72.6 | 3,550 / 101.8 |
| 64k | 2,330 / 100.5 | 2,028 / 58.0 | 2,495 / 57.2 |
| batch 4 at 1k, aggregate | 181.7 | 142.6 | 207.9 |

The gemma rows are `tp_fast084_gemma*.json`; its first 1k and 4k rows were
cold and were repeated. The code task at temperature 0: Inkling wrote 934 and
1,113 tokens at 190–213 t/s (4.5–6.0 s); gemma wrote 179 at 147–153 t/s
(1.3 s warm). Inkling's reasoning, which no control removes (§49), costs more
wall time than its decode saves.

| check | result |
|---|---|
| temperature 1.0, 4 runs | 4/4 distinct |
| temperature 0, 2 runs | **not identical**; the two code runs differed in length too |
| beside the full lineup, KV planned for 1M (default) | 34.65 GiB; evicted the lineup |
| beside the full lineup, `max_context_window` 262,144 | loading the lineup evicted Inkling; serving Inkling evicted the 8-bit |
| in `fast`'s slot, 262,144 | **pass**: +23.06 GiB (gemma takes 22.37), nothing evicted |

Not measured on Splash: long-context retrieval and cold 262k.

### Decision

Still no role. `fast`: on Splash Inkling decodes faster than gemma from 4k up
and fits its slot, but loses at 1k, prefills 10–25% slower, writes 5–6× the
tokens per answer, and the board puts its code ~15 points under gemma's 91.0
(§49). `coder`: speed was never the objection, and the checkpoint's code
scores are unchanged. `long`: on MLX Inkling now ties Qwen3.6 on cold 262k
prefill instead of trailing it 2×, so §49's argument there is gone. Qwen3.6
still has the stronger record (equal to the 8-bit on four suite groups,
§46–§47) and was not switched either; a tie does not make Inkling the better
candidate. Backlog A13 stays closed. Inkling's settings are back to §49's
(MLX, MTP on, no window cap).

## 51. Splash 1.7.3 on the Qwen models: the oQ4e gains most, the 262k pool does not explain the batch drop

2026-11-27, oMLX 0.8.4, Splash 1.7.3 (int8 KV, ANE prefill), the same sweep for
every arm: 1k twice, 4k, 16k, 64k, 128 tokens, batch 2 and 4 at 1k. Every
setting touched was restored afterwards. Not swept: Flash-Next (Splash needs
a GGUF), Coder-Next and Coder-3B (architectures Splash does not serve).

Two Splash rows are void: `tpot_ms` 0 and decode over 775,000 t/s, because
Splash delivered all 128 tokens together with the first one. Their TTFT then
includes the whole answer, so prefill is void too. Marked "void" below.
`throughput.py`'s `gen_short` check does not catch this shape.

### Qwen3.6-35B-A3B (`tp_splash173_q36.json`, `tp_mlx084_q36.json`)

| prompt | Splash 1.6.0 (§46) prefill / decode | Splash 1.7.3 | MLX on 0.8.4 |
|---|---|---|---|
| 1k | 5,374 / 195.1 | 5,462–5,676 / 232.8–234.6 | 4,734 / 106.2 |
| 4k | 6,090 / 165.5 | 6,213 / 131.7 | 2,933 / 106.1 |
| 16k | 5,354 / 250.7 | void | 5,578 / 92.6 |
| 64k | 3,215 / 114.5 | 3,477 / 173.8 | 3,441 / 79.0 |
| batch 2 / 4, aggregate | 307.3 / 418.7 | 294.4 / 378.1 | 158.8 / 250.2 |

About level with 1.6.0. Single-request decode moves ±20–50% by row, which at
128 tokens of DFlash2 output is within its content noise. Splash still decodes
1.2–2.2× MLX.

### Qwen3.8-27B-oQ4e (`tp_splash173_oq4e.json`, `tp_mlx084_oq4e_mtp.json`)

Never served on Splash before; draft `Qwen3.8-27B-DFlash2`, MTP off. Against
its shipped engine, MLX with MTP, on the same build:

| prompt | Splash prefill / decode | MLX + MTP prefill / decode |
|---|---|---|
| 1k | 916–1,092 / 111.4–112.2 | 580–650 / 15.0–34.0 |
| 4k | 1,027 / 91.3 | 688 / 57.6 |
| 16k | 999 / 141.3 | 776 / 57.3 |
| 64k | 772 / 91.6 | 630 / 49.0 |
| batch 2 / 4, aggregate | 120.6 / 128.9 | 83.2 / 118.8 |
| peak GB | 19.5–24.5 | 17.4–22.9 |

The MLX 1k rows are erratic (the first ran while Qwen3.6 was still unloading,
peak 37.5 GB); earlier MLX runs gave 59.1 and 61.5 t/s at 1k (`tp_oq4e.json`,
`tp_a10_oq4e_mtp.json`). Taking those, Splash decodes
the oQ4e 1.6–2.5× faster and prefills 25–60% faster, and it decodes faster than
the 8-bit on Splash does (56–70). Not checked on Splash: accuracy, sampling,
profiles, coexistence with the lineup. Backlog A14.

### The 8-bit with a 131k pool (`tp_splash173_8bit_131k.json`)

| prompt | 262k pool (§50) | 131k pool |
|---|---|---|
| 1k decode | 56.6–65.9 | 66.2–73.3 |
| 4k / 16k prefill | 1,098 / 824 | 890 / 845 |
| batch 2 / 4, aggregate | 80.8–84.2 / 90.7–98.9 | 101.9 / 97.5 |

Batch 4 is the same with either pool, so §48's 262k sizing does not explain
§50's halving of batch decode (217.7 on Splash 1.6.0 and oMLX 0.7.4.dev1). What
remains is Splash 1.7.3 or oMLX 0.8.4; 1.6.0 is still in the brew cellar if it
needs separating. The 8-bit stays at 262k.

**Correction (2026-11-28, §53):** separated. It is oMLX 0.8.4's corrected batch formula,
not Splash 1.7.3 or the pool.

## 52. Splash 1.7.3 round: Qwen3.6 ties the 8-bit on accuracy and loses on agent tasks; the oQ4e's accuracy holds on Splash, its memory does not fit

Backlogs A12 and A14, `bench/splash173_round.sh`, 2026-11-27 12:26–19:36 CET,
oMLX 0.8.4, Splash 1.7.3 (int8 KV, ANE prefill). Accuracy at 500 per suite,
deterministic, thinking off, uploaded to omlx.ai (§11). Every arm was restored
afterwards; quick doctor 24/24 (`doctor_after_splash173_round.json`).

### Splash 1.7.3 does not change accuracy

Paired against the stored Splash 1.6.0 runs (§46, §48), same questions:

| arm | group | 1.6.0 → 1.7.3 | pooled p |
|---|---|---|---|
| Qwen3.6 | reason | 63.0 / 94.2 / 43.4 → 63.2 / 94.4 / 43.4 | 0.86 |
| Qwen3.6 | code | 93.3 / 81.0 / 80.0 → 93.3 / 79.4 / 82.0 | 0.91 |
| the 8-bit | reason | 64.2 / 93.2 / 43.6 → 64.4 / 94.0 / 43.6 | 0.27 |
| the 8-bit | code | 92.7 / 79.8 / 82.8 → 92.7 / 79.4 / 83.4 | 1.00 |

Reason is mmlu_pro / gsm8k / mathqa; code is humaneval / mbpp / livecodebench.

### Qwen3.6 against the 8-bit (A12)

| test | Qwen3.6 | the 8-bit | p |
|---|---|---|---|
| reason, 1,500 questions | 63.2 / 94.4 / 43.4 | 64.4 / 94.0 / 43.6 | 0.80 |
| code, 1,164 questions | 93.3 / 79.4 / 82.0 | 92.7 / 79.4 / 83.4 | 0.71 |
| taskbench agent (`q36-agent` vs `qwen-agent`) | 207/220, rerun 198/220 | 218/220 | 0.003, rerun < 0.001 |
| taskbench code (`q36-code` vs `coder`) | 209/220 | 214/220 | 0.27 |

Accuracy is level, as in §46. The agent gap is not: the 8-bit failed 2 of 220
attempts, Qwen3.6 13 and then 22. §47 found the two level on an older build
(206 vs 209), but it had no `qwen-agent` control; this round has one.

The first Qwen3.6 run used a PlantUML checker that was not headless; the 8-bit's
ran after the fix (`taskbench.py`, `-Djava.awt.headless=true`). The rerun
(`task_splash173_q36_agent_headless.json`) rules that out: both runs fail the
same diagram tasks, `cpuml-multi` (5/5) and `cpuml-json` (4/5, then 3/5), plus
`bpy-nosort` 4/5. The rerun adds `hpy-stdin` 5/5, timing out at 30 s with the
same 79 tokens the first run passed with, and `hpy-intervals` 3/5. The answers
are not stored; a program that reads the process's stdin instead of the
patched `sys.stdin` would hang this way (assumed). The two runs differ by 12
against 3 attempts (p = 0.035), so Qwen3.6 under `q36-agent`'s sampling varies
more than the 8-bit does.

Long context through Splash 1.7.3, new haystack seed (cold, 0 cached):
retrieval 15/15 and multi-hop 3/3 at 64k, 131k and 262k; first-request
prefill 19.5 s, 59.7 s and 215.8 s. Profiles and thinking checks pass
(`check_q36_splash173_profiles.json`).

**Decision: no switch.** Equal on accuracy and long context, faster, and
measurably less reliable on the agent and diagram work `coder` and `plan` do.

### The oQ4e on Splash (A14)

| check | result |
|---|---|
| profiles (`check_oq4e_splash173_profiles.json`) | pass |
| temperature 0, 3 runs (`check_oq4e_splash173_greedy.json`) | identical |
| Splash against MLX + MTP, same build, reason | 61.0 / 92.0 / 41.4 vs 60.8 / 93.2 / 41.0, p = 0.72 |
| Splash against MLX + MTP, same build, code | 93.9 / 79.8 / 83.2 vs 93.3 / 78.6 / 81.0, p = 0.050 |
| against the 8-bit, reason | 8-bit better: p = 0.001 (Splash), 0.004 (MLX); mmlu_pro −3.4 to −3.6 |
| against the 8-bit, code | level, p = 0.85 (Splash), 0.21 (MLX) |
| coexistence with the 8-bit and gemma-26B-A4B (`coexist_oq4e_splash173.json`) | **fail**: 9 of 9 calls evicted a model |

The engine leaves accuracy where it was; Splash's code lead sits at the
boundary and is not claimed. The reason gap to the 8-bit is the quant, on both
engines. The September oQ4e livecodebench of 54.0 (§19) is not comparable to
today's 81.0: oMLX 0.7.1rc1 re-prompted 216 of its problems (§41).

The coexistence failure is memory. With no base `max_context_window`, oMLX
started Splash at its native 262,144 and budgeted 28.13 GiB for the oQ4e
(process 19.24 GiB). The 8-bit at 262k takes 39.79 GiB; the two make 67.92
GiB, and gemma's 22.37 puts the sum past the ~89 GiB ceiling, so each call
evicted the model two calls back.

### A context cap does not make it fit (`coexist_oq4e_splash173_{131k,64k}.json`)

Same test, the oQ4e's base `max_context_window` capped, 21:46–21:54 CET:

| oQ4e cap | Splash budget | three-model total | calls with eviction |
|---|---|---|---|
| none (262,144) | 28.13 GiB | ~90 GB | 9/9 |
| 131,072 | 24.06 GiB | ~86 GB | 9/9 |
| 65,536 | 22.03 GiB | 84.20 GB | 9/9 |

The binding limit is not the admission ceiling (~88–93 GiB) but the admission
soft target, which `engine_pool` evicts idle models down to before a load:
`ceiling × 0.90` under the `balanced` guard tier, 78.7–83.9 GB in the server
log. Each 65k of context costs the oQ4e about 2 GiB, so even zero context
leaves the three models near 82 GB. The `aggressive` tier (0.95, about 83.6 GB)
would still not hold 84.20, and §26 put that tier last.

The oQ4e therefore cannot move to Splash beside the 8-bit and gemma-26B-A4B on
this machine. Most of Splash's budget is fixed (weights, draft, runtime
reserve: 22.03 GiB at 64k against MLX's 16.6 GiB estimate), not KV. The oQ4e
stays on MLX with MTP. The cap was removed and the lineup restored; quick
doctor 24/24.

### Engines after the round (2026-11-27)

Splash 1.7.3 is the newest release in `incoai/tap` and serves every model here
it can. Splash knows the Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B,
Flash-Next and Flint families and Inkling-2-Mini; it serves no gemma, embedding
or reranker. So: the 8-bit stays on Splash (`splash_262k`); the oQ4e stays on
MLX + MTP (above); Qwen3.6, which is not in the lineup but keeps its trial
routes `:q36-code` and `:q36-agent`, moves its base engine to Splash
(`set_variant.py apply splash`, native 262,144 planned, 41.0 GiB budget), the
engine its §52 accuracy and taskbench were measured on. Its 4 profiles verify;
quick doctor 24/24. Flash-Next and Flint need GGUF; Inkling stays on MLX
because Splash did not repeat at temperature 0 (§50).

## 53. The 8-bit's batch decode did not halve: oMLX 0.8.4 corrected its batch formula

§50 and §51 reported the 8-bit's batch-4 decode at 1k falling from 217.7 t/s
(Splash 1.6.0, oMLX 0.7.4.dev1) to 90.7–98.9 (Splash 1.7.3, oMLX 0.8.4), with the
cause open. The cause is the instrument. 2026-11-28, oMLX 0.8.4.

### oMLX changed what `tg_tps` counts

`omlx/admin/benchmark.py::_run_batch_test` in 0.8.4 counts only the tokens
produced after the last request's first token, over that window. Its comment
says the earlier formula also counted tokens that early requests produced
while later ones were still queued or in prefill, which "made a batch wider
than the concurrency cap report about batch_size / cap times its real
throughput". The stored 1.6.0 row fits that shape: each stream reported
54.4 t/s, the same as a single request (55.9), and the batch took 8.39 s
wall, against 8.28–10.38 s on 1.7.3. A real halving of decode would have
roughly doubled the wall time.

### Splash 1.6.0 under oMLX 0.8.4 (`tp_splash160_8bit_omlx084_batch.json`)

oMLX's `splash_path` was pointed at the 1.6.0 cellar through a wrapper: the
cellar's own `bin/splash` runs `/opt/homebrew/opt/splash`, which is 1.7.3, and
oMLX then reports 1.7.3 serving. The run was repeated after that was found.
Same KV pool (262k), same draft, admin benchmark, 1k prompt, 128 tokens:

| | single decode | batch 2 aggregate | batch 4 aggregate | batch 4 wall |
|---|---|---|---|---|
| Splash 1.6.0, oMLX 0.7.4.dev1 (§44) | 55.9 | 108.1 | 217.7 | 8.39 s |
| Splash 1.6.0, oMLX 0.8.4 | 64.6 | 87.5 | 93.9 | 9.41 s |
| Splash 1.7.3, oMLX 0.8.4 (§50, §51, rerun) | 56.6–80.5 | 80.8–101.9 | 90.7–114.0 | 8.28–10.38 s |

On the same oMLX build the two Splash versions agree; only the oMLX version
moves the batch figure.

### Decode measured from each stream (`bench/batch_probe.py`)

The admin figure depends on the formula, so `batch_probe.py` sends N streaming
requests straight to oMLX (not through llm_queue) with unique ~1k-token
prompts and 512 tokens each, timestamps every chunk, and reports the decode
rate while all N streams are generating. Two repeats each
(`batchprobe_splash173_8bit.json`, `batchprobe_splash160_8bit_omlx084.json`):

| width | 1.6.0 while all decode | 1.7.3 while all decode | 1.6.0 wall | 1.7.3 wall | last first token, 1.6.0 / 1.7.3 |
|---|---|---|---|---|---|
| 1 | 78.8, 82.9 | 102.6, 98.8 | 58.4, 56.7 | 73.3, 71.9 | 2.3–2.9 / 1.9–2.0 s |
| 2 | 155.6, 149.4 | 172.6, 174.7 | 81.0, 74.5 | 90.5, 90.2 | 6.4 / 5.2–5.6 s |
| 4 | 263.4, 290.8 | 277.8, 285.2 | 91.9, 84.2 | 101.0, 101.7 | 15.4–16.1 / 13.8–13.9 s |

Wall is all completion tokens over the whole run, prefill included.

- Both versions batch decode: four streams decode at 2.6–2.9× one stream.
- Prefill does not overlap. The first tokens arrive about 2.8 s apart, one
  request after another, so at width 4 the streams all decode together for only
  2–3.5 s of a 15–19 s run. That is why wall throughput rises only 1.4–1.6× from
  width 1 to 4, as the concurrency dead end (§8) found on MLX.
- 1.7.3 is the faster release: about 20% on single-stream decode at 512 tokens
  and 10–20% on wall throughput at every width. The homelab llm-router was live
  during both runs; llm_queue was idle when they started (assumed for the rest
  of each run, as it was not sampled).

**Corrections:** §50's "batch decode about half" and §51's open cause are
withdrawn. The 8-bit stays on Splash 1.7.3. `throughput.py` batch rows from
before oMLX 0.8.4 overstate aggregate decode whenever the requests did not
prefill together, which on Splash is always.

### The 8-bit's correctness checks on 1.7.3

Run 2026-11-28, after the upgrade, because §44's checks and §48's 262k
retrieval were on 1.6.0:

| check | 1.6.0 (§44, §48) | 1.7.3 |
|---|---|---|
| profile sampling; client `temperature: 0` ignored (`check_splash173_8bit_profiles.json`) | 4/4 distinct | 4/4 distinct |
| thinking only on `reason`; budget 8192 | yes; max 8192 | yes; max 8192 |
| 262k through `qwen-long`, new seed (`longctx_splash173_8bit_262k.json`) | 5/5, 765 s cold | 5/5 and multi-hop, 693 s cold |
| temperature 0 repeats, forced sampling off (`check_8bit_splash173_greedy.json`) | not run | **no**: 2 of 3 identical |

The base model forces sampling at 0.6, so a client's temperature 0 is ignored
by design; the greedy check switched that off for its three calls only. Splash's
help says greedy output repeats only with `--verify-rows all`; the default
`auto` picks each cycle's verified rows by expected acceptance. The same was seen
for Inkling (§50), while the oQ4e repeated 3/3 (§52). Not established: whether
1.6.0 repeated, since §44 did not run this check. Served traffic samples anyway.
The accuracy suites run deterministic, and 1.7.3 matched 1.6.0 on them
(p = 0.27 and 1.00), so the variation is small next to suite noise (assumed
from that match, not measured).

## 54. `fast` audited: gemma-26B-A4B's win holds, its profiles served half the decided context

2026-11-28, oMLX 0.8.4. The owner asked whether an older model holding `fast`
was measured right. A read-only review of §40–§53 and the result files, then
three checks on the live engine.

### The evidence for the slot is sound

- **Same prompts.** Every comparison of gemma's livecodebench 91.0 (§41, §42,
  §46, §50, the dashboard card) is against runs whose stored prompts match it
  on all 500 questions: the 0.7.1rc1-or-later harness (§41). The prompts have
  not changed through 0.8.4.
- **Paired and thinking off.** Its wins over oQ4e (§41), Qwen3.6 (§46) and
  Flint (§42) are per-question McNemar on the same questions. Flint ran with
  thinking on, which it cannot switch off.
- **The known pitfalls count against it.** 20 livecodebench answers hit the
  16K cap, 16 of them looping, all scored wrong; mbpp lost 13 at its 2,048
  budget, gsm8k 8. Nothing was scored in its favour.
- **Where the slot was not won on everything.** Taskbench favoured oQ4e,
  191/220 against 219/220 (p = 0.00004, §41): gemma loosens return-type
  contracts. The decision weighed public suites and speed above that, and
  says so (`profiles/gemma4moe.py`).

### Defect: the profiles capped `fast` at 65,536, LiteLLM at 131,072

§41 decided 131,072, and its commit message and the profile docstring say so,
but `profiles/gemma4moe.py` stored `VERIFIED_CONTEXT = 65536` from 2026-10-20.
LiteLLM's `fast` admits 131,072 (`max_input_tokens`), so every prompt between
the two passed the proxy and was refused by oMLX: HTTP 400 "Prompt is too long:
… > 65536 maximum context length". Fixed to 131,072 and applied; an
84,414-token prompt to `g4m-agent` now answers (37 s cold). How many real
requests hit this is not known. `tests/test_context_caps.py` now fails if any
LiteLLM route admits more than its profile serves; it fails on the old value.

### MTP on the `fast` profiles (`check_g4moe_mtp_084.json`)

| check | result |
|---|---|
| `g4m-agent` and `g4m-code` sample at the profile temperature | 4/4 distinct each |
| temperature 0, MTP on, same prompt twice | 4 of 5 identical |
| temperature 0, MTP on against off | 3 of 5 identical |

The differences are late rewordings, after 285–487 characters, and the MTP-off
answer equals the second MTP-on answer in the one prompt that did not repeat.
So this is run-to-run numerical variation at near-ties, not MTP changing what
the model writes (assumed from these 5 prompts; §49's Inkling check used the
same method). The doctor's sampling check (§39) did not cover `g4m-agent`; it
does now.

### Not re-measured on 0.8.4

gemma's accuracy and taskbench exist only from 0.7.1rc1 (`acc_g4moe_*`,
`task_a10d3_g4moe_*`). Its throughput on 0.8.4 is higher than on rc1 (101.8
against 92.0 t/s at 16k, §50). oQ4e re-measured on 0.8.4 moved 81.4 → 81.0 on
livecodebench, which suggests little drift between builds; for gemma that is
assumed. mathqa was never run for it, and general and safety suites were never
run for `fast` at all (backlog A11).

## 55. vllm-metal agrees with Splash on the 8-bit's answers; `lcb_audit` cannot grade functional problems

Backlog B6 step 2, 2026-11-28. A second engine on the same weights, as a
cross-check for silent defects in oMLX or Splash (§23, §39, §54). vllm-metal
0.34.0 (Homebrew, own venv), the on-disk `mlx-community/Qwen3.8-27B-8bit`
loaded directly, `--language-model-only`, `--max-num-seqs 1`,
`--gpu-memory-utilization 0.30` beside the running lineup, no speculative
decoding. The first 150 livecodebench questions of `acc_splash173_8bit_code`
(§52) replayed through `bench/gguf_probe.py` at temperature 0, thinking off,
16,384-token cap. Both arms graded by oMLX 0.8.4's own grader.

| | Splash 1.7.3 (§52) | vllm-metal 0.34.0 |
|---|---|---|
| correct of 150 | 129 (86.0%) | 125 (83.3%) |
| only this engine right | 7 | 3 |
| completion tokens | 219,306 | 214,407 |

Exact McNemar p = 0.34: no difference this run can detect. All 150 prompts
match oMLX's `format_prompt`; no answer hit the cap; no request failed.
44 of 150 answers are byte-identical. The rest diverge as greedy decoding on
different kernels does at near-ties (§54 saw the same between MTP on and off);
token totals are within 2.3%. Result: `acc_vllm_metal_8bit_lcb150.json`.

**What this buys.** A reference engine that loads the same weights with no
conversion, starts in under a minute and does not touch oMLX's settings. The
next time a Splash or oMLX number looks wrong, the same replay settles whether
the engine or the model is responsible, in about 3 hours. It stays installed
and unserved. Its speed was not measured fairly: 16.6 t/s plain, and 4.5–7.5
t/s while oMLX served opencode on the same GPU.

### Defect: `lcb_audit` scores every functional answer as wrong

The probe's live score read 68/150 (45.3%). `bench/lcb_audit.py` replays oMLX's
extraction from before 0.7.1rc1; since 2026-10-15 oMLX re-prompts and re-scores
the 216 functional livecodebench problems (§40), and `lcb_audit` returns
`no_output` for every `class Solution` answer. Re-graded with `lcb_audit`, the
Splash reference fails the same questions, so the grader, not the engine, made
the 40-point gap. The results file now carries oMLX's verdicts, with the old
buckets kept as `lcb_audit_bucket`. No finding after 2026-10-15 used
`lcb_audit`, and its docstring now warns; the tools that import it
(`best_of_n.py`, `c9_decide.py`, `lcb_io_fix.py`) belong to lanes closed in
September. `bench/regrade.py`'s
documented invocation also needed oMLX 0.8.4's bundled `site-packages` on
`PYTHONPATH`; fixed.

## 56. The 6-bit oQ6 matches the 8-bit on Splash in less memory and nearly lets the oQ4e join it

Backlog A15, 2026-11-28, oMLX 0.8.4, Splash 1.7.3 (int8 KV, ANE prefill),
`bench/a15_round.sh`, `bench/a15_coexist_rerun.sh`, `bench/a15_taskbench.sh`.
`mlx-community/Qwen3.8-27B-oQ6` (23.3 GB on disk against the 8-bit's 28 GB),
the same DFlash2 drafter, the 8-bit's four profiles applied to it unchanged.
Every arm was restored afterwards; quick doctor 24/24.

### Accuracy: level

Paired against `acc_splash173_8bit_*` (§52), same build and grader, 500 per
suite, deterministic, thinking off, uploaded (§11).

| group | the 8-bit | the oQ6 | flips to 8-bit / oQ6 | pooled p |
|---|---|---|---|---|
| reason: mmlu_pro / gsm8k / mathqa | 64.4 / 94.0 / 43.6 | 64.0 / 94.4 / 42.4 | 31 / 25 | 0.50 |
| code: humaneval / mbpp / livecodebench | 92.7 / 79.4 / 83.4 | 95.1 / 80.4 / 83.0 | 51 / 58 | 0.57 |

500 questions cannot show equality (§28), but §19's 4-bit loss was p = 0.001
on the same instrument, and nothing of that size appears.

Taskbench, both arms through llm_queue directly, alternated, 44 tasks × 5:
`qwen-agent` 216/220 each; `qwen-code` 212/220 (8-bit) against 213/220. No
task discriminates, so this rules out a large agentic regression and nothing
finer (§31). The round's own taskbench runs went to LiteLLM, which has no
route for the oQ6, and failed on every call; those files
(`task_a15_oq6_agent.json`, `task_a15_oq6_code.json`) are empty records.

### Profiles and determinism: hold

All four profiles answer; client temperature is overridden (4/4 distinct);
thinking off where set and on with the 8,192 budget for `qwen-reason`;
temperature 0 repeats 3/3 (`check_oq6_splash_profiles.json`,
`check_oq6_splash_greedy.json`).

### Throughput: level up to 32k, the oQ6 about 20% faster at 64k

`tp_tp_a15_oq6_splash.json` (the label doubled its prefix) against
`tp_splash173_8bit.json`, 128-token generations, a day apart:

| | the 8-bit | the oQ6 |
|---|---|---|
| decode 1k / 4k / 16k / 64k | 56.6 / 68.4 / 60.7 / 69.7 | 100.4 / 93.5 / 94.4 / 62.5 |
| prefill 16k | 824 | 950 |
| batch 2 / 4 aggregate decode | 80.8 / 90.7 | 113.6 / 107.5 |
| peak memory at 16k | 32.7 GB | 26.5 GB |
| Splash budget at 262k | 39.79 GiB | 34.02 GiB |

Short generations make decode noisy, and drafter acceptance varies by prompt,
so the 55–75% gain below 64k is likely rather than settled. At 64k the oQ6 was
slower.

**Pass 1, 2026-11-29.** `bench/a15_tp_repeat.sh`: three
rounds per model at 16k, 32k and 64k, 512 tokens generated, order 8-bit/oQ6,
oQ6/8-bit, 8-bit/oQ6, both planned at 262,144 tokens, only the model under test
loaded of the two. Medians in `tp_a15_repeat_summary.json`
(`bench/a15_tp_summary.py`), each round's value in brackets:

| prompt | decode, the 8-bit | decode, the oQ6 | prefill, 8-bit / oQ6 |
|---|---|---|---|
| 16k | 122.6 (122.6, 127.1, 67.3) | 98.2 (132.0, 98.2, 73.3) | 1016 / 1073 |
| 32k | 108.3 (40.0, 114.7, 108.3) | 97.5 (88.9, 102.3, 97.5) | 932 / 963 |
| 64k | 72.2 (81.9, 72.2, 66.0) | 85.1 (87.2, 85.1, 84.0) | 765 / 790 |

Pass 1 was not isolated. A burst of three requests (qwen-code, qwen-reason,
g4m-agent) reaches llm_queue every ~5 minutes; Prometheus places bursts inside
three of the six rounds, two of them oQ6 rounds where the probe loaded the
8-bit beside the model under test. Where the bursts come from was not traced.

**Pass 2, isolated.** `bench/a15_tp_pass2.sh`, same design, order reversed
(oQ6 first). `bench/quiet_tp.py` starts each run after a burst has finished,
unloads the other model, and polls the queue every second while the benchmark
runs. The first 8-bit run caught a burst (its wait ended after one request of
three); it is kept as `tp_a15r2_8bit_r1_contaminated.json` and was rerun. All
six kept runs saw no queue traffic (`quiet.clean`). Medians in
`tp_a15_pass2_summary.json`:

| prompt | decode, the 8-bit | decode, the oQ6 | prefill, 8-bit / oQ6 |
|---|---|---|---|
| 16k | 130.2 (131.1, 130.2, 107.1) | 116.8 (116.8, 98.0, 146.9) | 1113 / 1133 |
| 32k | 89.4 (87.7, 89.4, 91.2) | 94.9 (89.4, 94.9, 113.2) | 911 / 933 |
| 64k | 69.9 (54.0, 75.9, 69.9) | 85.5 (86.4, 85.5, 81.2) | 802 / 807 |

Exact rank test over both passes' twelve rounds per length (6 against 6):

| prompt | decode medians, 8-bit / oQ6 | p | prefill medians | p |
|---|---|---|---|---|
| 16k | 124.9 / 107.5 | 0.94 | 1099 / 1115 | 0.31 |
| 32k | 90.3 / 96.2 | 0.62 | 918 / 933 | 0.09 |
| 64k | 71.1 / 85.3 | 0.004 | 782 / 803 | 0.18 |

One difference is real: at 64k the oQ6 decodes about 20% faster, every oQ6
round in 81–87 t/s and five of six 8-bit rounds in 54–76, in both passes.
Below that the two are level; decode at 16k spreads 67–147 t/s within one
model, so a single run says nothing (the day-old 60.7 vs 94.4 was two draws
from that spread). Prefill leans to the oQ6 by 1–3% and is not settled.

### Coexistence: one eviction at Splash start, then none

The oQ4e on Splash beside the oQ6 and gemma-26B-A4B, 3 rounds of 16k, twice:
once with the 8-bit reloaded by live traffic (`coexist_a15_oq6_oq4e`), once
with it unloaded (`coexist_a15_oq6_oq4e_clean`). Both runs behave the same.
The first call to the oQ6 starts its Splash process and evicts the oQ4e; the
oQ4e reloads on its call, and from then all three stay resident at a pool of
84.52 GiB, 8 of 8 calls without eviction, peak active wired memory 99.6 GB.
With the 8-bit in the oQ6's place (A14, §52) every one of 9 calls evicted.
The strict test fails on the first call; in use the cost is one oQ4e reload
(~25 s) after each oMLX restart.
Checked afterwards against Prometheus: the clean rerun (20:44:31–20:47:41)
fell between two queue probe bursts (20:43:30, 20:48:30), so no outside request
reached a model during it.

### KL against bf16 (§57)

Mean KL 0.110 and top-1 agreement 95.0% against bf16, where the 8-bit gives
0.045 and 97.2% and the three 4-bit builds, each of which lost 1.5–2.5 points
of reasoning, give 0.27–0.45 and 87–90%. The 6-bit loses measurably more than
the 8-bit at the token level and stays well short of the builds whose loss
reached the answers.

### Decision: the 8-bit stays (2026-11-29)

The owner kept the 8-bit for its quality. Nothing measured here shows the
oQ6 losing answers, but its KL against bf16 is 2.5 times the 8-bit's, and
500 questions per suite cannot rule out a loss smaller than ~8.7 points
(§28). The memory and 64k decode it buys were not worth that. The wiring
that a swap would have needed is kept below for a later reopen.

### What it would have taken to ship

LiteLLM's four `Qwen3.8-27B-8bit:*` routes
and the role aliases, opencode's model ids, `doctor.SHIPPED_VARIANT` and the
`splash_262k` context variant (keyed to the 8-bit), and the oQ4e moved to
Splash (A14) with its profiles verified there.

### Long context: holds at 131k and 262k (`longctx_a15_oq6_262k.json`)

`bench/a15_longctx.sh`, 2026-11-29, `Qwen3.8-27B-oQ6:qwen-long` on Splash 1.7.3
planned at 262,144 tokens (budget 34.02 GiB), the 8-bit unloaded. Same harness
and depths as §45.

| length | prompt tokens | retrieval | multi-hop | cold prefill |
|---|---|---|---|---|
| 131k | 130,760 | 5/5 | ok | 196 s |
| 262k | 261,826 | 5/5 | ok | 636 s |

Every repeat request hit the prefix cache (cached fraction 1.0 at 131k, 0.997
at 262k). The prefill times are not a comparison: queue probe bursts (see
Throughput) reached the 8-bit at 09:11 and 09:16 during the cold 262k prefill
and loaded it beside the oQ6. Retrieval is unaffected; the 636 s is an upper
bound for the oQ6, not a measurement against the 8-bit's 693 s.

## 57. KL divergence against bf16 ranks the 27B's builds; the oQ6 sits nearer the 8-bit than the 4-bits

A new instrument, `bench/kld.py`, 2026-11-29, oMLX's MLX 0.32.5 and mlx_lm
in-process (not oMLX or Splash, so it measures the weights, not the engine).
`mlx-community/Qwen3.8-27B-bf16` ran once over 220,537 tokens of text none of
the builds wrote, storing its top 64 log-probabilities per position
(`results/kld_cache/`, untracked, regenerable). Each build then ran over the
same tokens; KL(bf16 ‖ build) per position, with the mass outside bf16's top 64
as one tail bucket, so the figure is a lower bound on the true KL. Corpus:
GSM8K questions with their human step solutions, MMLU-Pro with the keyed
answer, HumanEval prompts, LiveCodeBench statements, this repo's Python, and a
32,768-token stretch of this file. Checks before the run: a build against its
own reference gives exactly 0 (`kld_smoke_self.json`); the vectorised formula
matches plain Python to 6e-7 and never exceeds the exact KL (`kld.py selftest`,
`tests/test_kld.py`).

### Results (`kld_27b_*.json`)

| build | KL mean | KL median | KL p99 | top-1 agree | KL, code + long text | reason vs the 8-bit (paired, 1,500) |
|---|---|---|---|---|---|---|
| 8-bit | 0.045 | 0.0004 | 0.63 | 97.2% | 0.0009 / 0.0013 | (control) |
| oQ6 | 0.110 | 0.0014 | 2.44 | 95.0% | 0.0028 / 0.0040 | −0.4 pts, p = 0.50 (§56) |
| OptiQ-4bit | 0.268 | 0.0086 | 6.53 | 89.7% | 0.014 / 0.022 | −1.5 pts, p = 0.07 |
| oQ4e | 0.314 | 0.0127 | 7.19 | 87.5% | 0.017 / 0.026 | −1.7 pts, p = 0.03; on Splash −2.5, p = 0.001 |
| 4-bit (RTN) | 0.452 | 0.0164 | 12.10 | 86.9% | 0.029 / 0.048 | −2.3 pts, p = 0.008 (§19) |

The paired column comes from `bench/paired_compare.py` on the stored reason
runs (each against the 8-bit control of its own build and engine). Every
column gives the same order, and it is the order of the measured losses.
The shipped 8-bit is not lossless either: one position in 36 picks a different
top token than bf16.

What the scale says, with five points: the three 4-bit builds sit at mean KL
0.27–0.45 and top-1 87–90%, and each lost 1.5–2.5 points of reasoning. The oQ6
sits at 0.11 and 95.0%, about 2.5× the 8-bit's distance and a third of the
nearest 4-bit's, and scored level. No build falls between 0.11 and 0.27, so
where a measurable loss begins inside that gap is open.

Depth: on the 32k stretch KL grows slowly with position for every build (the
oQ6 0.0027 below 1k to 0.0042 at 16–32k; the 4-bit 0.036 to 0.052) and never
jumps, so the loss accumulates over long context but does not break down.

### Caveats

- The chat-turn sources carry far higher KL than plain text (the oQ6: 0.29 on
  LiveCodeBench statements, 0.003 on code) and a *negative* change in
  perplexity for every build (the oQ4e −1.34 nats on MMLU-Pro). Those sources
  pack turns whose next text is not what the model would write: a user turn
  after a generation prompt, or a terse human solution where the model expects
  its own. A flatter, more quantised distribution scores better on such text,
  so dNLL there means nothing. Plain text (code, long, HumanEval) gives the
  expected order: dNLL 0.000, +0.001, +0.010, +0.013, +0.021 on code. KL stays
  valid as a distance on every source; it is just largest where the model is
  least sure.
- One corpus, one seed, five builds. The ranking matches the accuracy losses;
  a threshold read from it is a calibration of five points, not a law.
- Weights only. Splash adds int8 KV and the drafter; the served stack still
  needs the task tests.
- Builds of one checkpoint only. A different model has a different tokenizer
  and a different right answer.

### Running it broke the 8-bit twice

The bf16 pass (`bench/kld_round.sh`) unloaded the oMLX models to fit bf16's
54 GB. At 11:55 a queue probe made oMLX start the 8-bit on Splash; Splash's
memory planning found a 31.0 GB Metal budget against 33.3 GB needed and exited.
oMLX caches a failed load ("unavailable after a previous load failure") until
a model-discovery refresh, so the 8-bit stayed down until `POST
/admin/api/reload` at 12:09. Claude Code killed that run for low system memory
during the first comparison; the bf16 reference had been saved.

The comparisons (`bench/kld_compare.sh`) left the lineup loaded, assuming one
build of 15–28 GB fits beside it. It did not: oMLX's admission soft target
counts memory used outside oMLX, fell to 31–36 GB, and each probe burst made
it evict the 8-bit for gemma and gemma for the 8-bit (12:21, 12:27). The 12:27
reload failed Splash's memory audit; the failure was cached and the 8-bit was
down 12:28–12:47, until the script's restore called the reload. About 35
minutes of the quality tier lost in one day.

Two things follow. Any process that holds tens of GB beside oMLX shrinks its
admission target and can make it thrash the lineup; run it only with oMLX's
models deliberately unloaded and the queue quiet, or not beside the live stack.
And a cached load failure is invisible to supervision: neither the stack
supervisor nor the quick doctor clears it, though one call to oMLX's reload
does. That reload also unloads every model (seen again when the bf16 was
deleted later the same day), so the lineup has to be loaded after it.

### A second checkpoint: DaisyRose-27B (added 2026-11-30, §59)

The same corpus against `RadixArk/DaisyRose-27B` in bf16, its own reference
(`results/kld_cache/daisyrose_27b_bf16.*`, untracked). The last row compares
two bf16 checkpoints, so it measures how far RL training moved the model and
ranks nothing.

| build | reference | KL mean | KL median | KL p99 | top-1 agree | KL, code + long text |
|---|---|---|---|---|---|---|
| `krisfremen/DaisyRose-27B-oQ8e-mtp` | DaisyRose bf16 | 0.032 | 0.0002 | 0.39 | 97.7% | 0.0006 / 0.0010 |
| `netprojects/DaisyRose-27B-MLX-8bit` | DaisyRose bf16 | 0.046 | 0.0004 | 0.67 | 97.2% | 0.0009 / 0.0013 |
| DaisyRose bf16 | Qwen3.8-27B bf16 | 0.094 | 0.0015 | 1.82 | 95.2% | 0.0061 / 0.0104 |

### Adopted as a gate step

On 2026-11-29 the owner adopted KL as step 0 of the candidate gate (backlog
D3, D9) for any new build of a model already in the lineup. A mean KL of 0.27
or more, or top-1 agreement of 90% or less, closes the build without the
suites. 0.11 or less with 95% or more goes on to the suites expecting level.
Anything between runs the suites and adds a row here. The bf16 weights were
deleted after the run; the cached reference serves any build of the 27B, and
a corpus change needs the 54 GB download again.

## 58. Raising `iogpu.wired_limit_mb` would not give the models more memory: oMLX's guard binds first

Question: can the kernel's Metal limit (`iogpu.wired_limit_mb`, default `0`,
about 107.5 GiB on 128 GiB) go up so the models get more memory? §27 put ~97%
in thrashing territory; the band between was unmeasured. `bench/memory_watch.py`
ran as a LaunchAgent every 30 s from 2026-11-24 21:03 to 2026-11-29 14:25:
13,410 samples, no gaps, one boot, all at the default limit. The planned
second phase, one raised step, was not run: the baseline answered the
question. The agent is removed (`proxy/launchd/install.sh memory-watch`
restores it); the raw samples stay local.

### The lineup at rest (`memory_watch_lineup.json`)

`summary --lineup <the four lineup models> --workhours` keeps the 9,308
samples with exactly the 8-bit, gemma-26B-A4B, the embedder and the reranker
loaded (63.39 GiB), which drops the benchmark windows. Weekday 08–18 covers
2.5 workdays.

| | work hours (2,779) | other hours (6,529) |
|---|---|---|
| available (free + inactive + speculative + purgeable), p1 / p5 / p50 | 30.6 / 32.0 / 37.4 GiB | 34.2 / 35.8 / 37.9 GiB |
| oMLX ceiling (`model_memory_max`), p5 / p50 / p95 | 84.6 / 88.3 / 92.5 GiB | 87.5 / 89.1 / 104.9 GiB |
| fit limit (largest oMLX that keeps 8 GiB reclaimable), p1 / p5 | 86.0 / 87.3 GiB | 89.6 / 91.2 GiB |
| compressor, p50 / max | 8.6 / 16.4 GiB | 8.1 / 18.6 GiB |
| swap used, max | 0.04 GiB | 14.1 GiB (left over from 2026-11-29, below) |
| `kern.memorystatus_level`, min | 39 | 24 |

oMLX logged no memory refusal in the whole run.

### What binds

1. **oMLX's memory guard, not the Metal limit.** On the `balanced` tier the
   ceiling oMLX reports sits at its used memory plus the host's available
   memory, less about 12 GiB (ceiling − (used + available), p50 −12.4 GiB at
   work, −12.1 GiB otherwise). It reaches the Metal limit only when the host
   is idle: the work-hours maximum was 95.0 GiB, 12.5 below the 107.5 GiB
   limit. A higher limit would move the cap that is already out of reach.
   This is §27's finding again (the dynamic prefill ceiling sat below the
   admission cap) seen from the host side over five days.
2. **The default limit already exceeds what a workday can hold.** The fit
   limit says oMLX could grow to about 86 GiB at the worst 1% of work hours
   and still leave 8 GiB reclaimable; that is 21 GiB below the default limit.
   The fit limit is an estimate (it assumes growth comes out of reclaimable
   pages first); the guard's own ceiling, measured, lands in the same place.
3. **The real headroom is about 21 GiB beside the lineup.** The lineup holds
   63.4 GiB; the work-hours ceiling's p5 is 84.6 GiB. That is the room for
   KV and context or one more small model, and it moves with what else runs
   on the Mac (apps, the Docker VM), not with a sysctl.

So the lever for more model memory on this Mac is the guard (its tier or
`memory_guard_custom_ceiling_gb`) and what runs beside oMLX. The guard would
then be trading the 8 GiB margin away, so any change there needs the same
swap and refusal check this run made. Raising `iogpu.wired_limit_mb` is closed
as a dead end for day-to-day use; it matters only for a session with every
other application closed.

### The only swap came from a benchmark (`memory_watch_all.json`)

Across all samples, swap peaked at 55.1 GiB, the compressor at 94.7 GiB,
available fell to 7.4 GiB and `memorystatus_level` to 10. All 316 samples with
swap over 1 GiB fall after 2026-11-29 11:40: the bf16 download and the
`bench/kld.py` passes of §57, which held about 50 GiB outside oMLX. oMLX's guard
lowered its ceiling to 61.8 GB at 11:40 and evicted the lineup in turn, as §57
describes; the sampled ceiling went as low as 23.7 GiB. About 13 GiB of swap
was still allocated when sampling stopped. The other stress windows
(2026-11-27 11:00–12:00 and 2026-11-28 14:00–18:00, extra models or Splash
loaded) took available to 10–12 GiB and wired memory to 89 GiB but caused no
swap. The whole-run figures are therefore a benchmark worst case, not a
workday one (fit limit p1 47.8 GiB, min 3.8).

### Caveats

- 4.7 days of one owner's work, 2.5 workdays at rest, one of them (2026-11-27)
  cut by benchmark runs. A heavier application mix moves every number above.
- `model_memory_max` is the guard's ceiling at the moment of the sample, not
  a promise; it moved 82.9–95.0 GiB within work hours.
- "Available" leaves out memory macOS could get by compressing applications.
  Using it would mean pressure on them, which is what the 8 GiB margin keeps
  away from.
- The `memory_watch.py` docstring said the oMLX ceiling follows the Metal
  limit and would prove a raise took effect. It does not; corrected.

## 59. DaisyRose-27B: both 8-bit builds serve on Splash with the 27B's drafter; the oQ8e sits nearer its bf16

DaisyRose-27B (`RadixArk/DaisyRose-27B`) is Qwen3.8-27B with RL training
only, same architecture, 262,144 context. Two community 8-bit MLX builds were
candidates for the 8-bit's roles, `long` first. `bench/daisy_select.sh`,
2026-11-30 12:37–14:21, oMLX 0.8.4, Splash 1.7.3. The 8-bit was unloaded for
the round. The card benchmarks of both builds and the base were not used.

| | `krisfremen/DaisyRose-27B-oQ8e-mtp` | `netprojects/DaisyRose-27B-MLX-8bit` |
|---|---|---|
| build | oMLX 0.8.0 oQ: 98.1% at 8-bit g64, 1.9% at bf16 | mlx-vlm 8-bit affine g64, MTP in a separate file |
| size | 30.0 GB | 29.9 GB |

### Engine checks: both pass (`check_daisy_*.json`)

On Splash with `Qwen3.8-27B-DFlash2` as drafter, both serve. The 8-bit's four
profiles apply and verify unchanged. Thinking is off for code, agent and long
and on for reason, and the 8,192-token budget holds (max 8,192 of 8,192). A
client's temperature is overridden (4/4 distinct). Temperature 0 repeats
three times. A tool call through `qwen-agent` returns `read_file` with the
right path. On MLX with in-model MTP, temperature 1 gives 4/4 distinct
answers, so §39's greedy path does not apply to either.

### KL decides (§57)

Against DaisyRose's own bf16 the oQ8e is lower on every source and at every
depth to 32k: mean 0.032 against 0.046, top-1 97.7% against 97.2%. The gap,
0.015, is above the tie line set for this round (0.01). The oQ8e sits nearer
its bf16 than the shipped 8-bit sits to Qwen's (0.045), which points at oQ's
mixed precision. A Qwen oQ8e was not measured.

DaisyRose's bf16 against Qwen's: mean 0.094, top-1 95.2%, about the distance
of the oQ6 from Qwen (0.110). Most of the change is on chat-shaped sources
(livecodebench 0.27, mmlu_pro 0.11), little on plain code or long text (0.006,
0.010). The RL training moved the model moderately. Whether it moved it for
the better is for the suites.

**Decision:** the oQ8e goes on to the suites. The netprojects build and the
bf16 weights can be deleted; the KL cache keeps the reference.

### Throughput on Splash, one run each (`tp_daisy_*_splash.json`)

| prompt tokens | the 8-bit, stored (`tp_splash173_8bit`) | oQ8e | netprojects |
|---|---|---|---|
| 1k | 1,137 / 57 | 822 / 74 | 828 / 67 |
| 4k | 1,098 / 68 | 808 / 59 | 767 / 67 |
| 16k | 824 / 61 | 781 / 125 | 613 / 23 |
| 64k | 654 / 70 | 604 / 65 | 547 / 58 |

Prefill / decode, tokens per second. Decode is level with the 8-bit, so the
drafter still fits the fine-tune. The 125 and 23 at 16k are single outliers,
likely a probe burst (backlog B7). Prefill is 28% lower at 1–4k and 5–8% lower
at 16–64k, unexplained. `long` work is mostly prefill, so this needs a quiet
repeat before it counts.

### Cost to the live stack

The 8-bit was down 13:23–14:21. At the restore its Splash start failed and
oMLX cached the failure (backlog B7); the script's reload cleared it and the
quick doctor passed 24/24.

### Caveats

- One corpus, one seed. The tie line of 0.01 was set for this round, from
  §57's smallest gap that came with level accuracy (0.045 to 0.110).
- Throughput beside the live stack, one run per build, no quiet repeat.
- The suites follow below.

### The suites (2026-11-30 to 2026-12-01)

The oQ8e on Splash 1.7.3 with the 8-bit's four profiles, against the 8-bit
on the same engine. Paired McNemar on the questions where the two differ
(`bench/paired_compare.py`).

| test | the 8-bit | oQ8e | 8-bit only / oQ8e only | p |
|---|---|---|---|---|
| reason, thinking off: mmlu_pro / gsm8k / mathqa (`paired_daisy_oq8e_reason`) | 64.4 / 94.0 / 43.6 | 63.8 / 93.4 / 42.8 | 33 / 23 | 0.23 |
| code, thinking off: humaneval / mbpp / livecodebench (`paired_daisy_oq8e_code`) | 92.7 / 79.4 / 83.4 | 93.9 / 81.0 / 85.8 | 39 / 61 | **0.035** |
| reason, thinking on: mmlu_pro / gsm8k (`paired_daisy_oq8e_reason_think`) | 81.2 / 97.2 | 80.6 / 97.4 | 16 / 14 | 0.86 |
| taskbench agent through llm_queue (`task_a15_8bit_agent_q`, `task_daisy_oq8e_agent_q`) | 216/220 | 212/220 | 8 / 4 attempts | 0.39 |
| taskbench code through llm_queue (`task_a15_8bit_code_q`, `task_daisy_oq8e_code_q`) | 212/220 | 211/220 | 6 / 5 attempts | 1.0 |
| retrieval and multi-hop at 131k and 262k through `qwen-long` (`longctx_daisy_oq8e_262k`) | 5/5 and multi-hop at 262k, 693 s cold (§53) | 10/10 and both multi-hops; 276 s cold at 131k, 849 s at 262k | | |

- **Reason, thinking off.** A tie, and a close one: the two differ on 17 of
  500 mmlu_pro questions, near Splash's repeat noise (§45).
- **Code.** The oQ8e is better pooled; no suite is significant alone. The
  8-bit's arm is from 2026-11-27, not the same night, and Splash's 0.7% repeat
  flips (§45) are about 8 of the 100 discordant answers. Read it as a lead to
  confirm, not a win.
- **Reason, thinking on.** The first paired run in the served shape (open
  item 1 in `docs/METHOD.md`), as near as oMLX's harness allows: thinking on,
  answers capped at 8,192 tokens. A tie. The cap hit the same hard questions:
  49 and 51 mmlu_pro answers capped, 34 by both; on the answers that finished,
  90.0 and 89.8. gsm8k: 3 and 2 capped. The 8-bit's 81.2 / 97.2 is the first
  thinking-on reference here.
- **taskbench.** Level in total. One task flips every time:
  `hschema-nested`, where the oQ8e passes `env` as a list of
  `{"name", "value"}` pairs instead of the object the schema asks for, 5 of 5.
  The 8-bit passes it 5 of 5. One task is no significant difference, but it
  is deterministic and it is the JSON contract the agent clients depend on.
- **Long.** Retrieval passes everywhere, so it cannot prefer either. The cold
  262k prefill took 849 s against the 8-bit's 693 s, 22% slower, in line with
  the lower prefill above.
- **The first taskbench run is void.** The round sent it through LiteLLM,
  which has no route for the oQ8e's profiles; all 440 calls returned 400
  (`task_daisy_oq8e_task_*`). It was rerun through llm_queue, as for the oQ6
  (backlog A15).

### Reading

Against the adoption rule (no paired loss on a suite that decides the role,
no taskbench regression; `docs/METHOD.md`):

| role | verdict |
|---|---|
| `reasoner` | ties, thinking off and on; no reason to change |
| `coder` | a pooled lead (p = 0.035) against a stored arm; needs a same-night 8-bit code run before it decides anything |
| `long` | passes; prefill 22% slower at 262k, so worse for this role as it stands |
| agent profiles | level, with one deterministic schema failure |

The oQ8e is not adopted. The open question is the code lead: a same-night
paired rerun of the 8-bit's code suites (about 50 min, the 8-bit stays up)
settles whether it is real.

The 2026-11-30 round also triggered the outage in §60: its restore reloaded
oMLX with a request in flight.

### Decided under the rule, same session (2026-12-01)

`docs/METHOD.md` "Deciding" (δ = 2, same-session arms) applied to the oQ8e.
`bench/daisy_decide.sh` ran the 8-bit's code, then the oQ8e's code, reason
and taskbench, then the 8-bit's reason and taskbench, 13:24–17:10.

| role | primary comparison (`paired_decide_oq8e_*`) | oQ8e − 8-bit, 95% interval | verdict |
|---|---|---|---|
| `coder` | humaneval, mbpp, livecodebench at 500 | +0.95 [−0.59, +2.48], p = 0.27 | inconclusive |
| `reasoner` | mmlu_pro, gsm8k at 500, thinking off | −0.50 [−1.59, +0.59] | equivalent |
| taskbench agent / code (`task_decide_*`) | | 214 vs 217 / 208 vs 210 of 220 | level, no deterministic flip |

Code is inconclusive and the full suites (about 1,700 questions) cannot
narrow the interval enough, so the incumbent stays. Reason is equivalent, so
the tie-breaks decide: no deterministic flip; KL does not apply across
checkpoints; memory is level (29.3 against 28.9 GB on disk); prefill is
22–28% slower on the oQ8e. **The 8-bit stays.**

**Half the stored code lead was the 8-bit's own drift.** The 8-bit today
against its arm of 2026-11-27 (`paired_drift_8bit_code`): +0.95 points
[−0.37, +2.26], 61 of 1,164 answers flipped, 52 of them on livecodebench
(83.4 → 86.2). The stored comparison's +1.89 less this +0.95 is the same
session's +0.95. Reason repeated much more tightly: 7 of 1,000 flipped.

**A code repeat flips 5% of answers.** §45's 0.7% was measured on the reason
suites. On the same engine, oMLX 0.8.4 and Splash 1.7.3, a code repeat flips
seven times as many, almost all on livecodebench's long generations. The cause
is not established; Splash's batching is assumed.

**`hschema-nested` is not deterministic.** The oQ8e passed it 0 of 5 on
2026-12-01 morning and 1 of 5 in this session; the 8-bit 5 of 5 both times.
One pass in ten removed it from the strict deterministic-flip list, though
1/10 against 10/10 is a clear difference.

## 60. An unload drops a request without ending its response; llm_queue held every model behind it for 11 hours

*Added 2026-12-01. oMLX 0.8.4, Splash 1.7.3, LiteLLM as deployed since
2026-11-21.*

From 2026-11-30 21:12 to the next morning every role answered 429 after
600 s. Nothing alerted.

### What happened

| time | event | source |
|---|---|---|
| 21:12:06 | a probe started the 8-bit's load | oMLX `server.log` |
| 21:12:13 | the round's restore asked for the same load, got 409 "already loading", took it for a cached failure (backlog B7) and called `/admin/api/reload` | `daisy_round.log` |
| 21:12:23.401 | llm_queue granted a probe's streaming gemma request | queue log |
| 21:12:23.820 | gemma started it | `MTP path activated uid=18` |
| 21:12:23.824 | the reload unloaded gemma: `Unloading model: gemma… (immediate abort)` | oMLX `server.log` |
| after | oMLX reported 0 active requests and `request_abort: true`, but kept the response open and sent keep-alive frames | `/admin/api/stats`, `nettop` |

At 08:02 the next morning the queue's socket to oMLX and LiteLLM's socket to
the queue were both still open with empty buffers, and 18 bytes passed every
30 s on both: oMLX's keep-alive, relayed. The queue held 6–8 waiters and had
rejected 356 requests.

### Four defects

1. **oMLX: the unload path does not end in-flight requests.**
   `_stop_and_unload_engine` calls `engine.stop()`, which cancels the engine
   loop (`engine_core.py:480`) without putting a final output into the
   request collectors. The handler waits on `await collector.get()` with no
   timeout (`engine_core.py:1205`). The memory enforcer and the admin unload
   with `abort_active` call `abort_all_requests()` first and are not
   affected; reload and settings-driven reloads use the bare path.
2. **oMLX keeps an orphaned stream alive.** `_with_sse_keepalive`
   (`server.py:3098`) sends a keep-alive every 10 s while it waits for the
   next event, which never comes. Any timeout that measures silence is
   defeated.
3. **llm_queue had no deadline.** It waited for upstream EOF or the client's
   EOF. With one slot for all models, one orphaned request is an outage.
4. **Our restore traps reloaded on a 409 and while clients were active.**
   Four scripts carried the same code.

LiteLLM's `request_timeout: 2400` works. A throwaway container with the live
config against a fake upstream timed out at 20 s (timeout set to 20) for
silent and headers-only upstreams, streaming or not, and closed the socket
through Docker. It never fired here only because of the keep-alives.

### What else can trigger it outside a benchmark

| path | hangs a request |
|---|---|
| oMLX reload (app or `/admin/api/reload`) | yes, seen here |
| changing a loaded model's engine settings (app, `set_variant.py`) | likely, same function; not tested |
| admin unload with `abort_active` | no, aborts with an error first |
| LRU eviction when another model loads | no, never evicts a model in use |
| memory-pressure eviction | no, aborts with an error first |
| Splash process killed mid-stream | no, tested: an error frame and `[DONE]` within the same second |

### Fixes

- **llm_queue** cuts a request after `--max-hold` (2,400 s from grant) or
  after `--stall` (300 s) without real data once some has flowed. It answers
  504, or ends a started stream with an SSE error event, and frees the slot.
  oMLX's keep-alive frames do not count as data. The stall timer waits for
  the first real data because a cold 262k prefill sends only keep-alives for
  1,122 s. An orphan before the first token, as here, is cut at 2,400 s; one
  mid-generation after 300 s. In 54,065 completed requests since 2026-10-11
  none held the queue longer than 1,973 s. Tests:
  `tests/test_llm_queue.py` (`UpstreamDeadlineTests`).
- **`bench/restore_lineup.py`** replaces the four copies: a 409 waits for the
  load, only a real failure reloads, and the reload waits up to 600 s for an
  idle queue. Tests: `tests/test_restore_lineup.py`.
- **oMLX**: to be reported upstream; the bare unload path should call
  `abort_all_requests` as the others do.

### Also found

The live LiteLLM container's config mount is stale: the repo file was
replaced on 2026-11-30 at 14:07 (new inode) and the bind mount still points at
the deleted one. `get_credentials` logs a `FileNotFoundError` every 30 s. The
settings in memory are those read at start, so behaviour is unaffected until
the container is recreated.

### Open

- No alert covers a stuck queue; `llm_queue_oldest_wait_seconds` is exported
  but not alerted on.
- The settings-change path is untested.

## 61. The roles read under the decision rule: DaisyRose decided, the gemmas' code lead is real but stored

*Added 2026-12-04. Every stored paired comparison re-read under
`docs/METHOD.md` "Deciding" (δ = 2 points, 95% paired interval, same-session
arms) with `bench/paired_compare.py`. No new runs.*

### All 26 stored comparisons

| verdict | count | which |
|---|---|---|
| better | 7 | the gemma models against the Qwen 27B builds on code; the MoE against the oQ4e on reason |
| equivalent within ±2 | 11 | every engine comparison (Splash, MLX, bf16 and int8 KV, MTP); DaisyRose on reason, thinking off and on |
| inconclusive | 8 | differences of 1.3–4.4 points whose interval crosses the margin |

Under the old reading, 16 of the 26 ended "no significant difference"; 11
of those are equivalent and 5 inconclusive.

### By role

Only the DaisyRose rows ran with both arms in one session; every other row
is a stored arm and screens a candidate, it does not decide one.

| role | holder | challenger | evidence | challenger − holder, 95% interval (points) | verdict | note |
|---|---|---|---|---|---|---|
| `coder` | 8-bit | DaisyRose oQ8e | same session, 2026-12-01 (§59) | +0.95 [−0.6, +2.5] | **decided: 8-bit stays** | inconclusive; the full suites (about 1,700 questions) cannot narrow it enough |
| `coder` | 8-bit | oQ6, 6-bit build | §56 | within ±2 | **decided: 8-bit stays** | equivalent; the KL tie-break favours the 8-bit (§57) |
| `coder` | 8-bit | gemma-4-26B MoE | stored, §41, oMLX 0.7.1rc1, the 8-bit then on MLX | +5.2 [+3.1, +7.2] on 948 code questions | screening: better | taskbench 194 vs 210 of 220; return-type contract failures on every attempt (`py-diff` 0/5) |
| `coder` | 8-bit | gemma-4-31B | stored, §41 | about +4.6, inferred through the MoE (87.6 vs 88.2), not measured directly | screening: probably better | taskbench 209/220; tool calls 100%; 122,880-token cap; slower prefill; not resident now |
| `coder` | 8-bit | Qwen3.6-35B | §52 | tie | not adopted | loses on agent tasks |
| `reasoner` | 8-bit | DaisyRose oQ8e | same session, 2026-12-01 (§59) | −0.50 [−1.6, +0.6] | **decided: 8-bit stays** | equivalent, thinking off and on; prefill tie-break |
| `reasoner` | 8-bit | gemma-4-26B MoE | stored, §41 | +4.4 [+2.0, +6.8] | screening: inconclusive | thinking off only; the served thinking-on shape is untested |
| `reasoner` | 8-bit | gemma-4-31B | stored | −1.3 [−3.7, +1.0] | screening: inconclusive | |
| `fast` | gemma-4-26B MoE | oQ4e | §41, audited §54 | MoE far ahead | **holds** | |
| `long` | 8-bit | DaisyRose oQ8e | 2026-12-01 (§59) | retrieval 10/10, level | 8-bit stays | prefill 22% slower; the test cannot prefer a model |
| `embed`, `rerank` | Qwen3 0.6B | none | none | | no benchmark | |

### What it changes

- **`coder` has a live question.** Both gemmas screen about 5 points above
  the 8-bit on the code suites, past the margin even after the 1-point drift
  §59 measured between two 8-bit runs. The arms are six weeks old, the 8-bit
  has since moved to Splash, and livecodebench's harness changed in between,
  so it decides nothing. A same-session run (the 8-bit against gemma-31B
  and/or the MoE, code and taskbench) would. Backlog A17.
- **The rule has a gap for `coder`.** §41 kept `coder` on the 8-bit because
  the MoE loosens return-type contracts. The rule does not encode that:
  taskbench blocks only on a significant secondary loss (the MoE's was
  p = 0.077 against the 8-bit), and deterministic flips are only a tie-break
  after equivalence. As written, a confirmed +5 would pass. Whether repeated
  contract failures block a `coder` candidate is the owner's call. Backlog D10.


## 62. Flash-Next on mlx-serve: faster prefill, the same 70 GiB, so §27 stands

*Added 2026-12-05. mlx-serve 26.12.1 (MLX 0.33.0), served alone with oMLX
quit. `results/mlxserve_gate_fn_mixed48.json`, `bench/mlxserve_gate.py`.*

`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit` is a Flash-Next build for
mlx-serve, a second MLX engine, not oMLX: routed experts 4-bit, attention and
shared experts 8-bit, and the 51B n-gram table as a 32 GB `ngram_table.bin`
that oMLX's loader does not read. Its config.json records one 4-bit setting
for the whole model, so oMLX would build the 8-bit layers wrong (inferred
from the files, not tried). The uploader marks it superseded.

### What it costs

| measure | value |
|---|---|
| weights live (mlx-serve `/metrics.json`) | 74.7 GB = 69.6 GiB |
| MLX active after 7 calls, with the prefix cache | 81.8 GB = 76.2 GiB |
| n-gram table | 32.0 GB, mmapped into the page cache, not wired |
| load | 26 s to ready, table warmed in 2.6 s |

69.6 GiB is the oQ4e's 69.37 GiB loaded (§27) to within 0.3 GiB. The
co-residency arithmetic that closed Flash-Next is unchanged: beside the
8-bit's 28.29 GiB it is about 98 GiB of weights alone.

### What it does: 16k prompt to 512 tokens, fn-agent sampling

Each call opens with a unique line so the prefix cache cannot skip the
prefill (0 hits of 7). All 7 returned 512 tokens with `completion_tokens`.

| arm | wall, s | time to first token, s | decode, t/s |
|---|---|---|---|
| MTP, cold | 16.32 | 9.56 | 75.6 |
| MTP, 3 reps | 12.97, 13.94, 13.75 (median 13.75) | 7.07–8.17 | 86.6–91.6 |
| no MTP, 3 reps | 16.06, 15.81, 15.89 (median 15.89) | 7.58–7.80 | 61.9–62.6 |

- Prefill is about 2,100 t/s at 16.75k (16,753 tokens in 7.8 s), against
  §27's warm 1,070–1,244 on oMLX. MTP lifts decode by 1.4x on this prompt.
- End to end, 13.75 s against the oQ4e's 12.45 s on oMLX (§27). That figure
  went through LiteLLM on oMLX 0.6.x in September, so the two are not
  controlled against each other: neither engine is clearly faster.
- PLD speculation was on in both arms (mlx-serve's default), so "no MTP" is
  not plain serial decode.
- mlx-serve 26.12.1 binds 0.0.0.0 unless `--host` is given, and serves
  `/v1/models` as invalid JSON (a stray closing brace).

### Verdict

No change: Flash-Next stays closed on residency (§27). A different engine
and a different build change the speed by about 10% either way and the
resident cost by nothing, and residency was the reason. The scout's
`Flash-Next` exclude stays.

## 63. Splash 1.7.6 under the 8-bit: level on reason, faster prefill

*Added 2026-12-05. oMLX 0.8.5, Splash 1.7.3 → 1.7.6 (brew, 1.7.3 kept for
rollback), the 8-bit's shipped `splash_262k` variant.*

Splash 1.7.6 adds Qwen4 and RadixArk's DFlash2 draft for it (backlog A18), so
it replaced 1.7.3 under the shipped 8-bit. The 8-bit reloaded on 1.7.6, still
plans 262,144 tokens, and doctor passed 24/24.

| check | result | file |
|---|---|---|
| profiles: client temperature, thinking per profile, 8,192 thinking budget | all ok (4 of 4 distinct at temperature 0) | `check_splash176_8bit_profiles.json` |
| reason (mmlu_pro, gsm8k at 500) against `decide_8bit_reason` | 64.0 / 94.0 vs 64.0 / 93.4; +0.30 [−0.22, +0.82], equivalent within ±2; 7 of 1,000 answers flipped | `paired_splash176_8bit_reason.json` |
| retrieval and multi-hop at 131k and 262k | 10/10, multi-hop passes at both; cold prefill 225 s and 697 s | `longctx_a18_8bit_splash176.json` |

Throughput against `tp_splash173_8bit.json`, the repeat taken with no download
running:

| prompt | prefill 1.7.3 → 1.7.6, t/s | decode 1.7.3 → 1.7.6, t/s |
|---|---|---|
| 1k | 1,137 → 1,206 | 56.6 → 74.8 |
| 4k | 1,098 → 1,232 | 68.4 → 100.5 |
| 16k | 824 → 1,005 | 60.7 → 156.1 |
| 64k | 654 → 760 | 69.7 → 64.1 |
| batch 2 / 4 at 1k | | 80.8 / 90.7 → 101.4 / 100.1 |

The first 1.7.6 run (`tp_splash176_8bit.json`) showed prefill 17–28% lower at
1k and 4k; it ran while 345 GB downloaded to the same disk, and the repeat
without the download is faster than 1.7.3 at every length. Decode varies with
the drafter's acceptance on the prompt, so the 16k figure is not a general
speed-up. The reason comparison is against a stored arm 89 hours old:
screening, not a decision, and enough to keep 1.7.6 under the shipped model.

## 64. Qwen4-35B-A3B: not `fast`, and the only model here that reads 1M tokens

*Added 2026-12-05. Backlog A18. oMLX 0.8.5 (MLX path, the build's own MTP
head), Splash 1.7.6 for the 8-bit. The homelab gateway was stopped for the
runs after 13:00. Scripts `bench/a18_{rank,gate,fast,long}.sh`, profiles
`profiles/qwen4.py`.*

Qwen4-35B-A3B (released 2026-12-03, Apache 2.0) is the released form of the
`qwen4_exp` architecture Flash-Next previewed (§26): 35B total, about 3B
active, an MTP head, per-layer n-gram embeddings, a 1,048,576-token window.
Eight repos were downloaded and checked against the Hub's SHA-256 (199 files):
mlx-community's plain 4-, 6- and mixed 8-bit, the oQ4e, oQ6e and oQ8e builds,
Qwen's FP8 and RadixArk's DFlash2 draft.

### Two planned instruments did not apply

- **No FP8 reference.** mlx-vlm's Qwen4 loader dequantizes FP8 to bf16 on load
  (`mx.from_fp8(..., dtype=mx.bfloat16)`), so the FP8 costs the bf16's ~106 GiB,
  at the Metal limit. Measured from the code, not by loading it.
- **No KL step.** `bench/kld.py` loads through mlx_lm, which has no
  `qwen4_moe`; oMLX serves it through load-time patches (a remap onto its
  vendored `qwen4_exp`, key renaming, a virtual n-gram table loader). A first
  attempt to reproduce them outside oMLX failed on missing n-gram weights.
- **No Splash arm.** oMLX 0.8.5 hands a model to Splash only if it matches
  `SPLASH_FAMILIES` in `omlx/engine/splash.py`, which does not list Qwen4, so
  the setting is refused with HTTP 400 although Splash 1.7.6 serves it. The
  two runs labelled `_splash` are MLX repeats and reproduce the first runs.

### The builds, ranked on the reason suites

mmlu_pro and gsm8k at 500 through oMLX, thinking off, the lineup unloaded, the
mixed 8-bit as the reference arm (`paired_a18_*_vs_8bit.json`):

| build | GB | mmlu_pro | gsm8k | vs 8-bit, points [95% CI] | flips of 1,000 |
|---|---|---|---|---|---|
| mixed 8-bit | 59.9 | 61.8 | 95.8 | reference | |
| oQ6e-mtp | 48.7 | 61.6 | 96.2 | +0.1 [−2.0, +2.2] | 113 |
| oQ4e-mtp | 35.2 | 61.8 | 94.6 | −0.6 [−2.9, +1.7] | 132 |
| 6-bit | 46.1 | 61.2 | 94.6 | −0.9 [−3.0, +1.2] | 119 |
| oQ8e-mtp | 62.1 | 58.8 | 96.6 | −1.1 [−3.2, +1.0] | 113 |
| 4-bit | 32.2 | 57.6 | 95.2 | −2.4 [−5.1, +0.3] | 190 |

Every interval crosses ±2, so this ranks rather than decides. Between builds
11–19% of answers flip, against 0.7% between Splash repeats of one build: the
suites cannot separate builds this close, and the oQ8e's 58.8 is noise rather
than a worse build. The plain 4-bit is the one that leans away.

### The gate: the oQ4e fits in gemma's place, the oQ6e does not

`bench/candidate_gate.py --replaces gemma` and `bench/coexist.py` alternating
the 8-bit and the candidate at 16k for 3 rounds:

| build | resident | in gemma's place | alternating with the 8-bit |
|---|---|---|---|
| oQ4e | +34.4 GiB, pool 75.5 GiB | serves 16k, nothing evicted | 12/12 over two runs, no evictions; 4.2 s per call against the 8-bit's 15–17 s |
| oQ6e | 47.6 GiB | loading it evicts the 8-bit and embed/rerank | 12/12 served, every call an eviction, ~30 s each |

### `fast`: worse on code and reason, level on agent tasks

Same session against gemma-4-26B-A4B, order gemma, Qwen4, gemma; the 8-bit
loaded throughout; Qwen4 through `q4-agent` and `q4-code` (Qwen's
non-thinking sampling, thinking off, MTP-neutral; engine checks all ok,
`check_a18_oq4e_profiles.json`):

| axis | gemma | oQ4e | oQ4e − gemma | read |
|---|---|---|---|---|
| code: HumanEval / MBPP / livecodebench | 95.7 / 86.4 / 91.6 | 90.8 / 80.0 / 63.0 | −15.7 [−18.1, −13.3] | worse |
| reason: mmlu_pro / gsm8k | 70.8 / 95.2 | 60.8 / 93.2 | −6.0 [−8.7, −3.3] | worse |
| taskbench agent / code, 5 repeats | 193 / 194 of 220 | 206 / 206 of 220 | per-attempt p 0.66 / 0.85 | not measured different |
| prefill 4k–64k | 2,485–3,211 t/s | 4,234–5,977 t/s | 1.6–1.9x | |
| decode, single | 61–144 t/s | 80–186 t/s | 1.1–1.4x | |
| peak memory | 22–26 GB | 34–37 GB | +11.7 GB | |

The deterministic taskbench flips cut both ways: the oQ4e passes `py-diff` and
`cpuml-multi` 5 of 5, the return-type contracts gemma fails every time (§41),
and fails `hpy-stdin`, which gemma passes. livecodebench is the outlier at
−28.6, with thinking off as `fast` runs it. Under "Deciding" the code and
reason losses are significant and past the margin, so the oQ4e does not take
`fast`.

### `long`: 20/20 to 1M, prefill 8–11x the 8-bit's

`bench/longctx_quality.py`, five depths and one multi-hop question per length,
one haystack per length with the prefix cache reused. The 8-bit through
`qwen-long`; the oQ4e alone, everything else unloaded, through `q4-long` with
its cap lifted to 1,048,576 for the run:

| length | 8-bit | 8-bit cold prefill | oQ4e | oQ4e cold prefill |
|---|---|---|---|---|
| 131k | 5/5, multi-hop pass | 225 s | 5/5, multi-hop pass | 28 s |
| 262k | 5/5, multi-hop pass | 697 s | 5/5, multi-hop pass | 65 s |
| 512k | out of range | | 5/5, multi-hop pass | 171 s |
| 1M (1,048,221 tokens) | out of range | | 5/5, multi-hop pass | 468 s |

Where both run the test is at its ceiling and cannot prefer either (METHOD
Open 2). Beyond 262k it is pass or fail: the oQ4e reads its whole window, and
its 1M cold prefill is shorter than the 8-bit's at 262k. Its weaker reasoning
(above) is untested on questions that need reasoning over what it retrieves.

### Verdict

**`fast`: closed.** gemma-4-26B keeps it; the losses on code and reason
decide, the speed and the taskbench level do not offset them.

**`long`: open.** The oQ4e is the only model here that serves past 262k, and
quickly. Whether that earns a route for prompts beyond the 8-bit's window
waits for a long-context test that can tell two models apart where both run
(METHOD Open 2) and that asks for reasoning over what was retrieved. The
other Qwen4 builds can go; the oQ4e stays on disk for that test.

### What stays

`q4-*` profiles are stored and served, wired to nothing; `trust_remote_code`
is on for `Qwen4-35B-A3B-oQ4e-mtp` only, for Qwen's code byte-identical to
`Qwen/Qwen4-35B-A3B` at `849378c8db`, while it is benchmarked.

## 65. The open tests: thinking lifts Qwen4's code but its reason lead was the token cap; a harder long test ties

*Added 2026-12-06. One unattended run, `bench/open_tests.sh`, 20:45–02:24,
oMLX 0.8.5, Splash 1.7.6, the homelab gateway stopped. Follows §63 and §64.*

### The 8-bit's `reasoner`, thinking on, Splash 1.7.6 (METHOD Open 1)

mmlu_pro and gsm8k at 500, thinking on, the harness's 8,192-token answer cap:
80.8 / 97.8, against 81.2 / 97.2 on Splash 1.7.3 (§59). +0.1 [−0.8, +1.0],
equivalent within ±2, 23 of 1,000 answers flipped
(`paired_splash176_8bit_reason_think.json`). The role as served is unchanged
by the engine upgrade. Screening: the 1.7.3 arm is a stored one.

### Qwen4-35B-A3B-oQ4e, thinking on

**Correction (2026-12-06): the reason lead below is the token cap, not the
model.** oMLX's harness cuts a thinking answer off at 8,192 tokens and scores
it wrong. The 8-bit lost 50 mmlu_pro answers that way, the oQ4e 17. On the
443 mmlu_pro questions both finished the 8-bit is ahead, 399 to 392, and on
the 497 gsm8k questions both finished, 489 to 486. In service `qwen-reason`
stops thinking at its budget and answers, so the harness penalised the
longer thinker in a way clients never see. `paired_compare.py` now prints
capped counts per arm and warns when they differ, and `accuracy.py
--max-tokens` raises the answer budget for thinking runs. The paragraph is
kept as run.

**Reason.** 84.0 / 97.6, against the 8-bit's 80.8 / 97.8 from the same
night: +1.5 [−0.2, +3.2], inconclusive and leaning to the oQ4e; mmlu_pro
alone +3.2, p = 0.05 (`paired_a18_q4_vs_8bit_reason_think.json`). With
thinking off it sat 3.2 below the 8-bit and 10 below gemma (§64), so most of
§64's reason gap is the thinking switch. It also ran 3.6x faster: 20 min for
mmlu_pro against the 8-bit's 73 min.

**Code.** Thinking lifts every suite:

| suite | oQ4e off | oQ4e on | gemma off (§64) | 8-bit, stored `coder` arm |
|---|---|---|---|---|
| HumanEval | 90.8 | 97.6 | 95.7 | 90.9 |
| MBPP | 80.0 | 91.0 | 86.4 | 79.4 |
| livecodebench | 63.0 | 73.8 | 91.6 | 86.2 |

On against off: +10.3 [+7.8, +12.8]. On against gemma: −5.4 [−7.6, −3.2],
livecodebench still 18 down, so §64's `fast` verdict stands (and `fast` runs
thinking off). On against the 8-bit: +0.6 [−1.8, +3.0], better on HumanEval
and MBPP, 12.4 down on livecodebench; the 8-bit's arm is 107 h old, screening
only. livecodebench with thinking took 2 h 23 min.

### A harder long-context test, and it ties (METHOD Open 2)

`bench/longctx_hard.py`: 24 shipment records, a depot-forwarding chain with
managers, and two late corrections, spread from 2% to 98% depth; the same
facts at every length, only the filler grows. Ten questions per length, each
needing several facts at once: count, sum, max, a three-hop chain, and
totals after a correction. Same seed per length, so two models pair question
by question. Smoke runs fixed two harness faults before the real run: a
64-token answer cap cut off models that explain first (now 256), and name
scoring now takes the last manager an answer names.

| length | 32k | 65k | 131k | 262k | 512k | 1M |
|---|---|---|---|---|---|---|
| 8-bit (`qwen-long`, Splash) | 5/10 | 5/10 | 5/10 | 4/10 | out of range | out of range |
| oQ4e alone (`q4-long`) | 5/10 | 4/10 | 5/10 | 6/10 | 5/10 | 4/10 |

On the 40 shared questions: 2 discordant to the 8-bit, 3 to the oQ4e, exact
McNemar p = 1.0. By kind both models answer every chain, most max questions,
half the corrections, one count in eight to twelve and no sum. So the test
now has a range (it separates question kinds, and neither model is at the
ceiling or the floor), but it does not separate these two models, and 40
questions could only show a large gap. The oQ4e holds its level from 32k to
1M: dilution does not degrade it. Its 1M length took 8.5 min against the
8-bit's 11.6 min at 262k.

### Splash 1.7.6 outside oMLX

Splash refuses the oQ4e: the build ships its tokenizer as Python and no
`tokenizer.json`. The plain 4-bit serves, with RadixArk's DFlash2 draft. The
same streamed probe as §62, 16k prompt to 512 tokens, three warm reps
(`a18_probe_*.json`):

| | oQ4e on oMLX, MTP | plain 4-bit on Splash, DFlash2 |
|---|---|---|
| time to first token | 4.0–4.2 s | 3.3–3.5 s |
| decode | 148–151 t/s | 216–224 t/s |
| wall | 7.4–7.6 s | 5.7–5.8 s |

About 25% faster end to end, but across both engine and build, and the plain
4-bit sat 2.4 below the mixed 8-bit on reason (§64). Speed only.

### What it changes

- **A18 `long`: still open.** The harder test exists and ties; deciding a
  1M route now turns on whether "it serves past 262k at speed" is enough
  without a quality lead, which is the owner's call.
- **No `reasoner` lead.** The apparent thinking-on lead was the token cap
  (correction above); on the questions both models finished the 8-bit is
  slightly ahead. The oQ4e is faster at it, about a third of the time.
- **Open 1 has a second reference** (the 8-bit thinking on, Splash 1.7.6);
  Open 2 has an instrument, short of the power to separate close models.

## 66. Qwen4 under the reworked method: no role, `reasoner` inconclusive

*Added 2026-12-06. The first trial run end to end under `docs/METHOD.md` as
reworked that day: a screen of every role, then a challenge card per role
written before its run (`docs/challenges/2026-12-06-qwen4-*.md`), run by
`bench/a18_cards.sh` 09:09–12:59. oMLX 0.8.5, Splash 1.7.6, the homelab
gateway stopped.*

### The screen

| role | evidence | screen |
|---|---|---|
| `coder` | code suites thinking off, as served, against the 8-bit's stored arm: −9.7 [−12.3, −7.1] | out (beyond 5 points) |
| `fast` | `bench/fastbench.py` one pass: 136/148 against gemma's 135/148 | in |
| `reasoner` | §65's thinking-on run, level on the questions both finished | in |
| `long` | §65's first hard long test, 19 against 20 of 40 | in |

### The cards

| role | primary, candidate − incumbent | speed | secondary | verdict |
|---|---|---|---|---|
| `fast` | fastbench, 740 paired attempts: −1.49 [−3.75, +0.77] | 1.65x faster end to end (7.4 s against 12.2 s, 16k to 512) | tool-schema −5.33 [−7.88, −2.79], 3 tasks failed every time; code and reason suites thinking off −15.7 and −6.0 (§64) | not shown non-inferior, and blocked twice: gemma keeps it |
| `reasoner` | mmlu_pro and gsm8k thinking on, 32,768-token budget, 1,000 paired: 84.0 / 96.8 against 85.0 / 97.4, −0.80 [−2.44, +0.84] | 2.7x faster (tie-break only) | capped answers 6 against 9, level | inconclusive: the 8-bit keeps it |
| `long` | `longctx_hard`, 98 paired: −4.08 [−14.63, +6.47] | met (cold 262k prefill 65 s against 740 s; window to 1M) | | not shown non-inferior, as the card predicted: the 8-bit keeps it |

Notes that change how earlier results read:

- **The 8,192-token cap had been costing the 8-bit about four points.** With
  thinking on and a 32,768 budget its mmlu_pro is 85.0, against 80.8 under
  the old cap (§65). Thinking-on references before this section understate
  long thinkers. `max_tokens_override` applies to local oMLX runs: both
  result files record 32768.
- **fastbench's titles.** Qwen4 fails 7 of 10 title items every time by
  wrapping the title in a sentence; the prompt asked for at most 6 words but
  not for the title alone. A titles client takes the whole reply, so the
  failure is real, and the prompt should say "the title only" in the next
  revision. Without the titles the two models are level on fastbench, and
  Qwen4 keeps the file path in every compaction where gemma drops it in three
  of four.
- **The long test separates shapes, not totals:** Qwen4 answers more chains,
  the 8-bit more per-depot counts and maxima; Qwen4 holds its level from 131k
  to 262k while the 8-bit falls. At 49 questions per length it cannot reach
  ±2; about 400 per length would.
- The closing doctor failed once on "proxy reachable" (LiteLLM answered 404 at
  12:59); a rerun a minute later passed 24/24.

### What the reworked method did here

Every verdict follows from a rule written down before its run, and two of the
three were predicted on the cards (`fast` blocked by secondary checks
measured the day before, `long` unable to show non-inferiority at its sample
size). The reasoner comparison, run in the served shape with a budget large
enough that capping no longer decides it, turned §65's apparent lead into a
near tie. The method's open limits showed where expected: the long test's
power and the harness's missing thinking budget.

**Verdict:** no role for Qwen4-35B-A3B. The one result the rule left open was
`reasoner`: about 2,000 more paired mmlu_pro questions would decide it, and
the incumbent keeps the role meanwhile.

### Addendum, 2026-12-06 23:18: `reasoner` equivalent, blocked by memory

The card's one further run (mmlu_pro at 1,500, thinking on, 32,768-token
budget, Qwen4 first this time) pooled with the first by question id:
2,400 paired questions, Qwen4 − 8-bit = **−0.08 [−1.31, +1.14], equivalent**
within ±2 (113 discordant one way, 111 the other). On this run alone the
8-bit scored 83.3 and Qwen4 84.0; capped answers 44 against 22 of 1,900.

The tie-breaks favour Qwen4: no taskbench evidence, KL does not apply, and
it is smaller (33.0 GB loaded against the 8-bit's 39.8 GB, whose Splash KV
pool is sized for 262k) and 2.3–2.7x faster. But a `reasoner` beside the
8-bit (still `coder` and `long`), gemma and the embed/rerank pair is
95.6 GB loaded, above oMLX's 80.9 GB soft target and ~90 GB ceiling; the
gate in that configuration was not run, and the plain 4-bit loaded beside
the lineup the day before evicted gemma and embed/rerank. So the 8-bit
keeps `reasoner` until a gate with the lineup Qwen4 would join passes. The
card left that gate out: it is required for every role (`docs/METHOD.md`,
role specs), and a card should list it explicitly.

The gate in that configuration ran on 2026-12-07
(`results/a18_gate_reasoner_beside.json`): loading Qwen4 beside the shipped
lineup evicted gemma and the embed/rerank pair, and the gate rejects it. The
trial closes with no role: Qwen4-35B-A3B matches the 8-bit as a reasoner at
less memory and more than twice the speed, and this machine cannot hold it
beside the models that hold the other roles.

## 67. The hard long test measured adding and sampling: version 3

> **Correction 2026-12-08 (§70):** the 8-bit's base model carries
> `force_sampling` at temperature 0.6, so v3's "temperature 0 on the bare
> model" never reached it: its v3 baseline was sampled at 0.6.

*Added 2026-12-07. Two controls on `bench/longctx_hard.py` version 2 with the
8-bit through `qwen-long` (temperature 0.3, thinking off), then a rework.
`results/longhard_control_facts_only_8bit.json`,
`results/longhard_control_repeats_8bit.json`.*

### The controls

**Facts only.** The same 49 questions per length, asked on the facts alone:
about 980 prompt tokens, no filler. The 8-bit scored 15/49 and 14/49 on the
facts behind the 131k and 262k haystacks, below its 29/49 and 20/49 with the
filler in place (§66).

| kind | facts only, both seeds | in the 131k and 262k haystacks (§66) |
|---|---|---|
| sum, per-depot sum, difference | 0/28 | 3/28 |
| chain | 1/24 | 18/24 |
| count | 5/8 | 0/8 |
| max, min | 7/16 | 12/16 |

Arithmetic fails with no context to get lost in, so those 14 questions per
length measured adding, not reading. Chains fail on a bare list and pass in
the haystack, so the score also depends on how the facts are presented.

**Repeats.** The facts-only archive asked three times: 16, 14 and 16 of 49,
and 9 of 49 questions (18%) changed outcome between repeats. In a paired
comparison those flips count as discordant pairs that neither model earned,
on top of the ±10-point interval §66 reported between two models.

### Version 3

`bench/versions.py` records `longctx_hard` v3, not comparable with v1 or v2:

- **no arithmetic.** Sums and differences are replaced by exhaustive-recall
  questions scored as sets: every shipment of a category, every shipment to a
  depot, every depot a category reached, every category a depot took. Counts,
  largest, smallest, chains and the correction stay; "which depot took the
  most" counts shipments instead of adding crates;
- **temperature 0 on the bare model, thinking off,** so a repeat gives the
  same answer. The role's profile samples at 0.3; the test now measures the
  weights at the window, not the sampler;
- **a facts-only control in every run,** with each kind reported as the drop
  from the control;
- **about 200 questions per length:** two haystacks of 48 shipments over six
  categories and eight depots, 95 questions each. The facts depend on the
  haystack, not the length, so one control covers every length.

### The 8-bit's v3 baseline

`results/longhard_v3_8bit.json`, 2026-12-07, the bare `Qwen3.8-27B-8bit`,
Splash 1.7.6, 190 questions per length:

| kind | facts only | 131k | 262k |
|---|---|---|---|
| all | 103/190 | 134/190 | 95/190 |
| chain | 26/72 | 63/72 | 32/72 |
| list every shipment to a depot | 15/16 | 15/16 | 13/16 |
| list every shipment of a category | 8/12 | 3/12 | 2/12 |
| categories a depot took, depots a category reached | 20/28 | 21/28 | 18/28 |
| counts (category, depot) | 12/28 | 8/28 | 9/28 |
| largest, smallest, most shipments | 20/32 | 22/32 | 19/32 |
| correction | 2/2 | 2/2 | 2/2 |

What it shows:

- the test now separates the two lengths: 134 against 95 of 190, where v2
  read 29 against 20 of 49 with sampling noise on top;
- chains still score higher in the haystack than on the bare list (63/72
  against 26/72), so the presentation effect survives temperature 0. For
  chains the control is no floor; read them by length. The 40 chain
  failures at 262k are complete answers, 18 of them the same wrong surname;
- the list kinds behave as intended: high on bare facts, falling with length;
- counts are low even on bare facts (12/28), so they still measure counting
  more than context.

**A sizing fault, found and fixed in this run.** The first 262k pass put the
prompt at 262,088 tokens, 456 over its target, which left 56 tokens to
answer in: 36 answers stopped mid-sentence and the 262k score read 62/190.
The harness now holds back a further 0.5% of the window and records each
answer's finish reason; the re-run (260,777 prompt tokens, no answer capped)
replaced the 262k rows (`results/longhard_v3_8bit_262k.json`). The control
and 131k rows predate the finish-reason field; 131k left 130k tokens spare.

## 68. Long test v4 validated: it separates two models, but temperature 0 does not repeat

> **Correction 2026-12-08 (§70):** the 8-bit ran sampled at temperature 0.6
> (`force_sampling` on its base model), Qwen4 at temperature 0. The repeat
> failure below is that sampling, not the stack, and the Qwen4 lead mixes
> model and sampling.

*Added 2026-12-07. The draft v4 of `bench/longctx_hard.py` (bench/versions.py)
run three times, 11:00–16:12: the 8-bit twice (runs a and b) and
Qwen4-35B-A3B oQ4e once, bare, temperature 0, thinking off, 553 questions per
length plus a 553-question control. Splash 1.7.6 for the 8-bit, oMLX's own
engine for Qwen4 (`trust_remote_code` on for the run only, off again after).
`results/longhard_v4_8bit_a.json`, `results/longhard_v4_8bit_b.json`,
`results/longhard_v4_oq4e.json`; the comparison is
`bench/longctx_hard_validate.py`. The validation tests were agreed before the
runs: repeats agree on at least 98% of answers, the control scores at or above
every length on every kind, and the paired interval between two models is
within ±2.5 points.*

### Scores

| | control | 131k | 262k |
|---|---|---|---|
| 8-bit, run a | 435/553 | 397/553 = 71.8% [67.9, 75.4] | 369/553 = 66.7% [62.7, 70.5] |
| 8-bit, run b | 425/553 | 408/553 = 73.8% [70.0, 77.3] | 379/553 = 68.5% [64.5, 72.3] |
| Qwen4 oQ4e | 461/553 | 455/553 = 82.3% [78.9, 85.2] | 455/553 = 82.3% [78.9, 85.2] |

### The three tests

| test | result | passes |
|---|---|---|
| repeats agree on ≥98% of answers | 1,412 of 1,659 (85.1%); the answer text was identical for 708 (43%), and for 333 of 553 (60%) even on the 3,100-token control | no |
| control at or above every length | 8-bit: chains at both lengths (179 and 176 against 158 of 192), largest at 262k by one question; Qwen4: ten kind-and-length cases, eight of them by one to three questions | no |
| paired interval within ±2.5 | Qwen4 − 8-bit **+13.0 [+9.9, +16.2]** against run a, **+11.1 [+8.0, +14.3]** against run b, 1,106 paired; ±3.1 | no, narrowly |

What the failures mean:

- **Temperature 0 does not make a run repeat on this stack.** v3's design
  assumed it would (§67) and never measured it. Run b − run a is
  +0.66 [−1.19, +2.52] over all 1,659 paired questions, the control
  included, and **+1.9 [−0.4, +4.2]** over the 1,106 at 131k and 262k.
  The interval contains 0, so no bias is shown, but a repeat can move the
  score by up to 4 points: the noise costs interval width. Flips concentrate in the
  per-category-per-depot lists (81) and chains (77). Batched decode and
  prefix-cache reuse are plausible causes; neither is confirmed.
- **Chains score higher in the haystack than in the control** even with the
  control in the haystack's section format, so the filler between facts
  helps the 8-bit chain them; the format was not the cause (§67's guess).
- **±3.1 against ±2.5:** the test reads a moderate difference cleanly, and a
  2-point non-inferiority margin is still out of reach at this size.

### Against v2, the only Qwen4 result before

v2 read Qwen4 − 8-bit as −4.08 [−14.63, +6.47] on 98 paired questions, with
the order of the two models reversed between 131k and 262k (§66). v4 puts
Qwen4 ahead at both lengths, +8.5 to +10.5 at 131k and +13.7 to +15.6 at
262k, each interval clear of zero. The lead holds under two checks:
- **scoring:** rescoring largest and smallest on the first identifier named,
  because Qwen4 states the answer first and then names the corrected shipment,
  so the last-identifier rule cost it 43 of its 72 (54 right on the first identifier, 11 as scored; the 8-bit's 43 do not move);
- **capped answers:** dropping the pairs where either answer hit the 256-token
  cap (35 and 37 pairs; at the two lengths the 8-bit hit it 27 and 29 times, Qwen4 8).

Under these checks the lead reads between +9.6 and +16.9.

### Faults v4 still has

- largest and smallest are scored on the last identifier, which penalises an
  answer that states the result first;
- lists of a whole category (about 16 identifiers) fail even on the control
  for the 8-bit (1/18), though recall per list is 0.77–0.86;
- 2% of answers hit the 256-token cap: runaway lists, and answers that cite
  their evidence;
- the cost: 2 h 04 m and 1 h 13 m at 262k for the 8-bit's two runs, 29 m
  for Qwen4.

**Not decided here:** whether v4 replaces v3. v3 stays the long role's
version until then. No role changes: Qwen4 still fails the gate beside the
lineup (§66).

## 69. Long test v4.1 fails its pre-registered validation; Qwen4 reads long context far better

> **Correction 2026-12-08 (§70):** as for §68: the 8-bit was sampled at 0.6
> and Qwen4 was not. Tests 1 and 3, and the 24-point lead, are confounded by
> sampling; re-run with the 8-bit greedy before reading them.

*Added 2026-12-07. Long test "v4.1" (registry v5) against the criteria in
`docs/validation/longctx_hard_v5.md`, written and committed before the runs.
The 8-bit twice (16:31–20:21 and 21:06–23:46), Qwen4-35B-A3B oQ4e once
(20:21–21:06), bare, temperature 0, thinking off, 925 questions per length
plus a 925-question control. `results/longhard_v5_8bit_a.json`,
`results/longhard_v5_8bit_b.json`, `results/longhard_v5_oq4e.json`;
`python3 bench/longctx_hard_validate.py v5`.*

### Scores

| | control | 131k | 262k |
|---|---|---|---|
| 8-bit, run a | 665/925 | 563/925 = 60.9% [57.7, 64.0] | 483/925 = 52.2% [49.0, 55.4] |
| 8-bit, run b | 660/925 | 556/925 = 60.1% [56.9, 63.2] | 507/925 = 54.8% [51.6, 58.0] |
| Qwen4 oQ4e | 827/925 | 775/925 = 83.8% [81.3, 86.0] | 729/925 = 78.8% [76.1, 81.3] |

### The four tests

| # | test | result | passes |
|---|---|---|---|
| 1 | retest within ±2.5, containing 0 | run b − run a **+0.92 [−1.32, +3.16]** on 1,850 paired | no |
| 2 | control at or above each length | every run; no kind more than 2 standard errors above its control | yes |
| 3 | half-width at most 2.5 | Qwen4 − 8-bit **+24.8 [+22.2, +27.4]** and **+23.8 [+21.2, +26.5]**: half-widths 2.61 and 2.63 | no, narrowly |
| 4 | at most 1% capped | 8-bit 194 and 180 of 2,775 (7.0% and 6.5%); Qwen4 0 | no |

**Verdict under the pre-registered rule:** v5 stays a draft and v3 remains the
`long` role's version.

### What the runs show

- **The repeat is worse than v4's and gets worse with length.** Outcomes
  agreed on 1,403 of 1,850 measured questions (75.8%). Identical answer text
  by length:
  - control: 613/925 identical text, 816/925 same outcome;
  - 131k: 401 and 724;
  - 262k: 293 and 679.

  The cause is under test tonight (`bench/t0_repeat.py`).
- **The control now works as a floor.** No kind beat its control in any run.
  In v4 and v3 chains did. Answering through an `Answer:` line, with depot
  and manager asked separately, removed the presentation effect.
- **The 8-bit does not keep to one line.** 7% of its answers ran to the
  512-token cap. They narrate a scan of the archive section by section; 2 of
  run a's 194 are repetition loops. 93% of its replies gave the `Answer:`
  line, against Qwen4's 2,773 of 2,775. Test 4 failed on the model's
  behaviour, not on the budget's size, but it failed.
- **Qwen4 reads long context far better than the 8-bit on this test.** It
  leads by 24 points at both lengths. Dropping every pair with a capped
  answer still leaves +21.1 [+18.3, +23.8]. The lead is widest on lists
  (every shipment to a depot: 26/36 against 5/36 on the control) and chains
  (308 against 214 of 384 at 131k).
- **Cost:** 3 h 50 m and 2 h 40 m per 8-bit run (262k alone 2 h 55 m and
  1 h 46 m), 45 minutes for Qwen4.

### What it means for the `long` role

Nothing changes yet. v3 decides, and Qwen4 still fails the gate beside the
lineup (§66). On v5, a test not yet adopted, the gap is far beyond any
non-inferiority margin: on long-document reading Qwen4 is the better model.
The memory gate, not the evidence on quality, keeps it out.

## 70. The 8-bit's "temperature 0" was sampling at 0.6: `force_sampling` on its base model

*Added 2026-12-08. Night of 2026-12-07 to 2026-12-08, the homelab gateway
off. `results/t0_repeat_8bit.json`, `results/longhard_v5_8bit_c131.json`,
`results/longhard_v5_oq4e_b131.json`, `results/night_probe_*.json`.*

### Why the 8-bit does not repeat

`bench/t0_repeat.py` asked haystack 0's 307 control questions twice in each
of four setups. Every setup repeated equally badly:

| setup | identical text | same outcome |
|---|---|---|
| Splash with the DFlash draft, as served | 209/307 | 267/307 |
| Splash, no draft | 201/307 | 267/307 |
| oMLX's engine, no draft | 200/307 | 259/307 |
| as served, prefix cache defeated | 199/307 | 265/307 |

So the engine, the speculative draft and the prefix cache are not the cause.
On the first 80 of those questions:

| request | identical text |
|---|---|
| temperature 0 | 50/80 |
| temperature 0, top_k 1 | 53/80 |
| temperature 1e-5 | 50/80 |
| temperature 0, top_p 1 | 44/80 |
| temperature 0, seed 1 | 80/80 |
| temperature 0, seed 2 | 77/80 |
| seed 1 against seed 2 | 36/80; 33 against 46 correct |
| temperature 0 against temperature 1.5, both seed 7 (first 40) | 37/40 |
| control: gemma bare, no override, temperature 0 twice (first 40) | 37/40 |

The request's sampling fields are ignored and the seed decides the answer:
the requests are sampled. A request at temperature 1.5 answers as one at 0
does. A model without the override repeats at temperature 0 about as well
as the 8-bit does with a fixed seed (37 of 40, so greedy decoding here
repeats about 92%, not 100%). The 8-bit's base-model settings in oMLX read
`force_sampling: true`, temperature 0.6, top_p 0.95, top_k 20. §7 records
that `force_sampling` is deliberately *not* set on the base model, so that
`bench/accuracy.py --sampling deterministic` keeps working. No other base
model has it: gemma, the 4-bit and Qwen3.6 read false. Qwen4's reads false,
and Qwen4 repeated its v4.1 131k run on 869 of 925 identical texts (903 same
outcome), against the 8-bit's 396 and 401 of 925. The setting has been there
since at least 2026-10-03: oMLX's settings backup of that date
(`model_settings.json.bak-pre-unpin`) has it, and the 2026-09-05 backup
(`results/backup/`) does not. How it got there is not known.

What it touches:
- **The long test from v3 on.** Every bare-8-bit run was sampled at 0.6, and
  Qwen4 ran at 0. §67's baseline, §68's and §69's repeat failures and the
  24-point Qwen4 lead are all confounded by sampling (corrections added
  there). The v4.1 control-as-floor result and Qwen4's own numbers stand.
- **The accuracy suites: probably not, but open.** `bench/accuracy.py` asks
  oMLX's accuracy runner for its `deterministic` sampling profile, a
  server-side choice separate from the model's settings. Repeat 8-bit runs
  agree on 98.6–99.4% of thinking-off outcomes (mmlu_pro and gsm8k, 500
  each), against 79% for the long test at 131k. Whether `force_sampling`
  overrides that profile is untested; §7's statement that it would was never
  measured either.
- **The doctor** checks that profiles force sampling, not that base models
  do not, so it passed throughout.

### Quiet-night speed bars

Measured as served, the lineup loaded, each call cold (a unique first line):

| what | calls | result | stored bar |
|---|---|---|---|
| 8-bit `qwen-long`, asked for 261,000 tokens | 3 | **210,720 prompt tokens**: time to first token 466–486 s | 697–740 s at 262k |
| gemma `g4m-agent`, 16k to 512 | 4 | 12.1, 14.6, 12.1, 14.1 s end to end (decode 71–85 tok/s) | 12.1–12.4 s |
| 8-bit `qwen-code`, 16k to 512 | 4 | 28.5–29.2 s (decode 60–65 tok/s) | |

- The probe's size estimate undershot: the long call was 210,720 tokens, not
  262k, so it does not replace the 262k bar. Free memory read 0.1 GB at the
  start of the probe, with 4.7 GB swapped.
- Gemma varied by 20% with nothing else running: two calls decoded at 85
  tok/s and two at 71–73. Live-stack interference does not explain all of
  the fast role's speed noise.

**Open, the owner's call:**
- clear `force_sampling` (and the sampling fields) on the 8-bit's base model;
- re-run the 8-bit's v4.1 validation runs greedy;
- test whether `force_sampling` reaches the accuracy runner's
  `deterministic` profile: one suite twice on the 8-bit with the setting
  cleared, compared with the stored runs.

## 71. Flash-Next alone reads its full 262k window

*Added 2026-12-10. `results/longctx_fn_oq4e_solo.json`. The oQ4e checkpoint
re-downloaded the same day; nothing else loaded.*

Flash-Next has no role since 2026-12-10: it is picked by hand in opencode,
with the lineup unloaded. Its profiles were capped at 131,072 tokens, half
the checkpoint's native 262,144, because nothing above 131k had been
measured (§26). `bench/longctx_quality.py` ran through `fn-code` (thinking
off), with the cap lifted for the run:

| | 131k | 262k |
|---|---|---|
| prompt tokens sent | 130,760 | 261,826 |
| retrieval, depths 0.05–0.95 | 5/5 | 5/5 |
| multi-hop | pass | pass |
| cold prefill (first question) | 54 s | 120 s |
| later questions, prefix cache | 1–8 s | 2–8 s |

- About 2,180 tokens/s of cold prefill at 262k. The 8-bit's stored bar is
  697–740 s at 262k (§70).
- No request was refused for memory. Peak memory was not recorded, so the
  headroom at 262k is unmeasured.
- Thinking on (`fn-reason`) at this length was not run.

**Applied:** all three `fn-*` profiles, their LiteLLM entries and the
opencode entries now allow 262,144 tokens. `fn-code` and `fn-agent` also
take the vendor's `presence_penalty` 1.5 (1% of decode with MTP,
`results/fn_mtp_check.json`; its effect on quality is unmeasured). The
window holds only with Flash-Next alone: beside the 8-bit it does not
serve at all (§27).

## 72. The cards against the served profiles; the penalty works on Splash only

*Added 2026-12-11. Backlog D11. `profiles/cards.py`, `bench/penalty_probe.py`,
`results/penalty_probe.json`. Cards read 2026-12-11 from the upstream repos.*

### What the cards say

| upstream | thinking | non-thinking |
|---|---|---|
| Qwen3.8-27B, Qwen3.8-Flash-Next | 1.0 / 0.95 / 20, penalty 0 | 0.7 / 0.80 / 20, `presence_penalty` 1.5 |
| gemma-4-26B-A4B-it | 1.0 / 0.95 / 64, "across all use cases" | the same |

The quant repos carry no card. `profiles/definitions.py` cited "Qwen's
published guidance" as 0.6 for thinking; the Qwen3.8 card says 1.0. The 0.6
comes from earlier Qwen cards.

### The served profiles against them

`python3 profiles/cards.py`: 10 of the 12 live profiles deviate.

| profile | deviates on |
|---|---|
| `qwen-code`, `oq-code` | penalty 0 (card 1.5) |
| `qwen-agent`, `oq-agent` | temperature 0.3 (card 0.7), penalty 0 |
| `qwen-reason` | temperature 0.6 (card 1.0) |
| `qwen-long`, `oq-long` | temperature 0.3, top_p 0.9 (card 0.8), penalty 0 |
| `g4m-code` | temperature 0.7, top_p 0.8 (card 1.0, 0.95) |
| `g4m-agent` | temperature 0.3, top_p 0.8 (card 1.0, 0.95) |
| `fn-agent` | temperature 0.3 (card 0.7) |

`fn-code` and `fn-reason` match.

### Does the penalty arrive?

A greedy request asking for "banana" 120 times, penalty 0 against 1.5, and a
code prompt to 300 tokens for the decode rate, penalty interleaved, bare
models, straight to oMLX:

| model, engine | penalty 1.5 changes the text | decode, penalty 0 → 1.5 |
|---|---|---|
| 8-bit, Splash with the DFlash draft | **yes**: 400 tokens → 94 | 118.7 → 118.6 tok/s (1.00x) |
| oQ4e, oMLX's MTP path | **no**: 400 bananas both ways | 89.1 → 88.4 (0.99x) |
| oQ4e, penalty set in a profile | **no**: 400 both ways | 92.1 → 87.2 (0.95x) |
| gemma, oMLX's MTP path | no: 200 both ways | 138.3 → 135.4 (0.98x) |

- On Splash the card's penalty works and costs nothing measurable.
- On oMLX's MTP path it does nothing. MTP is not dropped either: the speed
  barely moves. A profile carrying 1.5 there is configured and inert (§24).
  `profiles/definitions.py` expected the opposite, MTP dropped and the
  penalty applied.
- Flash-Next runs on the same oMLX MTP path, so §71's "fn-code and fn-agent
  take the vendor's presence_penalty 1.5" is probably inert. Not measured:
  Flash-Next cannot load beside the 8-bit.
- Gemma's card asks for no penalty; its row only shows the engine path.

### Base models that force sampling

The doctor's new check "no base model forces sampling" (the 8-bit's case,
§70) found two more: `Qwen3.8-Flash-Next-oQ4e-mtp` (1.0 / 0.95 / 20, thinking
on) and `Qwen2.5-Coder-3B-8bit` (0.1 / 0.95 / 20). Neither is routed bare
through LiteLLM. Any bare-model benchmark on Flash-Next would have been
sampled at its thinking set.

### Applied 2026-12-11

- `qwen-*`, `oq-*` and `fn-agent` moved to their card's values
  (`profiles/apply.py`, all stored and served). The 8-bit's profiles carry
  `presence_penalty` 1.5; the oQ4e and Flash-Next profiles carry 0, the card's
  1.5 marked not applicable on that engine in `profiles/cards.py`.
- Checked through the full chain, not just stored: the banana prompt through
  LiteLLM's `coder` and `long` aliases stopped at 76 tokens, against 400
  with no penalty. The client sent temperature 0; the profile won.
- `force_sampling` and the sampling fields cleared on the Flash-Next and
  Coder-3B base models. The scheduled doctor then passed 25 of 25.
- `g4m-*` (the `fast` role) moved after a check in one session, gemma at
  the served 0.3 / 0.8 / 64 against a temporary profile at the card's
  1.0 / 0.95 / 64, 5 repeats each (`results/task_d11_*_g4m_*.json`):

  | suite | served 0.3 | card 1.0 | card − served, 95% interval |
  |---|---|---|---|
  | fastbench, 740 paired attempts | 684/740 | 679/740 | −0.68 [−1.55, +0.20], equivalent within ±2 |
  | tool-schema, 300 paired attempts | 300/300 | 299/300 (one `query-lt`) | −0.33 [−0.99, +0.32], equivalent within ±2 |

  The served arm reproduced the stored bar (682/740, 300/300). Through
  LiteLLM's `fast` alias afterwards, a river name asked 10 times came back
  7 distinct, against 1 of 10 from the bare model at 0.3 and 5 at 1.0: the
  card's temperature arrives. `python3 profiles/cards.py`: all 12 live
  profiles match their card.

### Benchmarks through LiteLLM (D11 step 3)

Three benchmark-only LiteLLM entries (`bench-qwen-code`, `bench-qwen-reason`,
`bench-g4m-code`) point straight at oMLX's profiles, skipping llm_queue so the
suites keep their batch of 8. They sit in access group `bench`: a client key
gets 403 on them, and the bench key gets 403 on `coder`.
`bench/accuracy.py --litellm ENTRY` hands oMLX's accuracy runner the entry as
an external endpoint; oMLX never uploads external runs. Results are stamped
as draft versions (`accuracy` v2, `accuracy_thinking` v3), not comparable with
the greedy runs.

The spike, 2026-12-11 (`results/acc_d11_spike_*.json`):
- **sampling arrives.** `mmlu_pro`, 40 questions through `bench-qwen-code`
  twice: 31 and 28 correct, identical answers on 31 of 40. The runner sends
  temperature 0; the profile's 0.7 won. A greedy run repeats about 99% (§70).
- **thinking arrives,** though the record hides it. `gsm8k`, 20 questions
  through `bench-qwen-reason`: 19 correct, 142–537 completion tokens, all
  stopped. The runner keeps only the final `content`, and its `thinking_used`
  reads its own setting, which it forces off for external endpoints. One
  question asked directly through the same entry returned 272 reasoning
  tokens, as `reasoner` does (183). That thinking ran in the spike itself is
  inferred from this, not recorded.

## 73. gemma for `coder` at card settings: better on the suites, blocked by one task

Backlog A17, run 2026-12-11 13:39–17:07 (`bench/a17_coder.sh`), card
`docs/challenges/2026-12-11-gemma-moe-coder.md`. Both arms at their vendor's
sampling (D11): the 8-bit through `bench-qwen-code` (0.7 / 0.80 / 20,
penalty 1.5), the gemma MoE through `bench-g4m-code` (1.0 / 0.95 / 64).
Accuracy v2 draft; the homelab gateway kept running.

| measure | the 8-bit | the MoE | difference, 95% interval |
|---|---|---|---|
| code suites, 1,164 paired | 82.1% | 89.3% | +7.13 [+5.13, +9.13] |
| humaneval / mbpp / livecodebench | 92.7 / 78.4 / 82.4 | 93.9 / 85.0 / 92.0 | p 0.79 / <0.0001 / <0.0001 |
| taskbench, 5 repeats | 209/220, 42/42 capable | 195/220, 39/42 | −3.33 [−6.67, 0.00] per attempt |
| tool-schema, 5 repeats | 295/300 | 300/300 | +1.67 [+0.22, +3.12] |
| capped code answers | 7 | 29 | |

- **The suites lead holds at card sampling and grows:** +7.1 against the
  greedy screen's +6.0 (§61). Discordance 12.6% (147 of 1,164), inside the
  card's 13–16% forecast; the interval's half-width, ±2.0, matches it.
- **The contract rule blocks it.** taskbench `py-diff` asks for `chunk(xs,
  n)` "splitting a list into lists" and asserts equality with a list of
  lists. The MoE returns a generator on all five attempts; the 8-bit returns
  a list on all five. Reproduced after the run. Under METHOD Open 9 (settled
  2026-12-11) a 5/5 against 0/5 blocks whatever the p-value. Two other
  taskbench tasks (`puml`, `pycode`) went the 8-bit's way on some attempts,
  not all.
- The 8-bit's one all-or-nothing loss is `math-timeout` in the tool-schema
  suite; the rule blocks candidates only.
- The MoE's code arm took 112 minutes against 76, with four times the capped
  answers: at temperature 1.0 it writes longer. Speed is a tie-break for
  `coder` and was not read.

The 8-bit keeps `coder`. The verdict is provisional until D11 step 6 adopts
accuracy v2. Whether `py-diff` measures a contract or an unstated preference
(a generator of lists also "splits a list into lists") is a question about
the task, not this run; changing it now would be fitting the test to the
result, so it waits for the owner and, if changed, a new card.

## 74. The incumbent at card settings: code repeats flip 11.6%, the reasoner holds

Backlog D11 step 4, run 2026-12-11 17:08–20:02 (`bench/d11_step4.sh`), the
8-bit through the LiteLLM benchmark entries at the Qwen3.8 card's sampling.
Accuracy v2 and accuracy_thinking v3 drafts; the gateway kept running.

**Code repeat noise.** The 8-bit's code suites a second time
(`acc_d11_code_8bit_b`), paired against A17's run of the same model and
profile (`results/paired_d11_repeat_code.json`):

| suite | run a | run b | flips |
|---|---|---|---|
| humaneval | 92.7 | 93.3 | 7 of 164 |
| mbpp | 78.4 | 81.6 | 44 of 500 |
| livecodebench | 82.4 | 82.8 | 84 of 500 |
| pooled, 1,164 | 82.1 | 83.8 | 135 (11.6%), +1.63 [−0.32, +3.59] |

- A repeat at 0.7 / 0.80 / 20 flips 11.6% of answers, against about 5% greedy
  (§59) and 12.6% between the 8-bit and the gemma MoE in A17 (§73). Most of
  the flips in a two-model comparison at card sampling are repeat noise; the
  paired interval already counts them, so a single run per arm reads to
  about ±2.0 on 1,164 questions. A17's +7.13 is well outside that.
- No drift: the interval contains 0. mbpp moved +3.2 on its own (p 0.023,
  0.068 after Holm), the size of effect a single-suite reading at 500 cannot
  separate from noise.
- The `coder` bar at card settings: 82.1–83.8% pooled (two runs).

**The reasoner's bar.** mmlu_pro and gsm8k at 500, thinking on, 32,768-token
budget, through `bench-qwen-reason` (1.0 / 0.95 / 20): 85.4 and 97.0, no
capped answers. Paired against the greedy run of 2026-12-06
(`acc_card_reason_8bit`, 85.0 / 97.4): 21 flips each way over 1,000
questions, +0.00 [−1.27, +1.27] (`results/paired_d11_reason_greedy_vs_card.json`;
stored arm and different versions, so a description, not a decision).
Thinking at temperature 1.0 changes 4.2% of answers against greedy and
neither direction wins: the `reasoner` bar is unchanged by D11.

Assumed, not measured: the reasoner's repeat noise at card sampling. One run
only; 42 discordant of 1,000 against a greedy arm puts an upper bound near
4%, well under the code suites'.

## 75. Long test v6 passes its validation, after a LiteLLM refusal at 262k

Backlog D11 step 5. Criteria pre-registered in
`docs/validation/longctx_hard_v6.md` (owner-approved and committed
2026-12-11 before any run). Runs 2026-12-11 21:00 to 2026-12-12 03:10,
`bench/longctx_v6.sh`, then a rerun of one half (below). Each model at its
card's non-thinking sampling through a LiteLLM benchmark entry.

**The fault.** In the scripted night every one of the 8-bit's 262k
questions, 925 per run, came back 400 from LiteLLM's pre-call check: "Context
Window exceeded". `bench-qwen-long` had no `max_input_tokens` of its own and
took the 262,144 that `long` sets on the same underlying model, and LiteLLM
counts with the OpenAI tokenizer: the 262k prompt, 260,066 Qwen tokens,
counts 262,489 there (`/utils/token_counter`). `bench-q4-long` has no limit at
all, so Qwen4 was unaffected. Fix: the bench entry carries its own
`max_input_tokens` 524,288, so oMLX enforces the real window; `long` keeps
262,144 (`/model/info`). Assumed, not tested: `long` itself refuses real
prompts within about 0.5% of its window for the same reason.

**The rerun and the merge.** Only the missing half was rerun: the 8-bit at
262k, runs a and b back to back (00:30–03:10), the first prompt accepted at
261,696 tokens. The control, the 131k half and both Qwen4 runs are kept from
the night. `results/longhard_v6m_*.json` merge them; each file names its
sources. Deviations from the pre-registration, both recorded here: the
8-bit's 262k half ran a, b rather than in the A B B A order, and an entry's
limit changed after registration (not a criterion). Whether the homelab
gateway was stopped is not recorded.

| test | reading | result |
|---|---|---|
| 1 retest, 8-bit | b − a +1.57 [−0.53, +3.66] on 1,850 | pass |
| 1 retest, Qwen4 | +0.49 [−0.82, +1.79] | pass |
| 2 control | every run's control above both lengths; no kind >2 SE above control | pass |
| 3 near-tie | 8-bit 2.10 / √2 = 1.48; Qwen4 0.92 (limit 2.0) | pass |
| 4 capped | 270 questions capped by either model in any run; dropping them: +20.98 [+18.46, +23.50], same reading | pass |
| 5 separation | Qwen4 − 8-bit, two runs each: +25.57 [+23.21, +27.93] | pass |

Scores (share correct): the 8-bit 54.8 / 57.8 at 131k, 51.1 / 51.2 at 262k,
control 70.3 / 70.1; Qwen4 80.5 / 82.3 at 131k, 77.6 / 76.9 at 262k, control
88.0 both. `results/longhard_v6m_criteria.txt` holds the validator's output.

- **The 8-bit's retest passes pooled and not per length.** At 131k alone,
  b − a is +3.03 [+0.22, +5.83] (176 of 925 answers flip); at 262k it is
  +0.11. The pre-registered test pools both lengths. 17% of the 8-bit's
  answers change between runs against 7% of Qwen4's.
- **The cap costs the 8-bit about 4.6 points of the gap.** It stops 6.4% of
  its answers at 512 tokens (177 and 168 of 2,775), Qwen4 0.1%. With those
  questions out the gap is +21.0 rather than +25.6; either way far above 0.
- **v5's +24 was not the greedy Qwen4 arm.** Both sampled, Qwen4 leads by
  25.6.

v6 meets its criteria. Adoption as the `long` role's version is the owner's
call (D11 step 6). A `long` decision under v6 would favour Qwen4 by about 25
points; Qwen4 failed the gate beside the shipped lineup (§66), so that is a
memory decision, not a measurement one.

## 76. Vendor settings adopted: the case, and what it costs

Backlog D11 step 6, decided by the owner 2026-12-12. accuracy v2,
accuracy_thinking v3 and `longctx_hard` v6 are the current versions
(`bench/versions.py`); greedy accuracy runs stamp the old versions and do not
pair with them. `docs/METHOD.md` carries the instruments, role specs and
bars.

| | before (greedy rule) | after (card rule) |
|---|---|---|
| what a benchmark sampled | "temperature 0", but three base models forced sampling, so the 8-bit's greedy arms ran at 0.6 (§70, §72) | each model at its vendor card's values, through LiteLLM, as served |
| served profiles matching their card | several did not (`qwen-reason` 0.6 against 1.0, the penalty missing; §72) | 12 of 12 |
| code repeat flips | about 5% (§59) | 11.6% (§74) |
| gemma − 8-bit, code suites | +6.0, stored arms (§61) | +7.13 [+5.13, +9.13], same session (§73) |
| `reasoner` mmlu_pro / gsm8k | 85.0 / 97.4 | 85.4 / 97.0; +0.00 [−1.27, +1.27] (§74) |
| long test | v4 0 of 3 tests, v5 1 of 4 (§68, §69) | v6 5 of 5 (§75) |

**For.** A benchmark now measures what clients get. The accuracy bars hardly
move, so nothing decided greedy is reversed by the change itself; only the
gemma `coder` card was reopened (A17), and it reads the same way. The long
test separates two models with both retests containing 0, which no earlier
version managed.

**Against, recorded with the adoption.** v6 passes partly because its tests
1 and 4 were rewritten after v5 failed them. On v5's rules the v6 data fail 2
of 4: the 8-bit's retest +1.57 [−0.53, +3.66] is not within ±2.5, and 6.4% of
its answers are capped against a 1% limit. The 8-bit also drifts at 131k on
its own (+3.03 [+0.22, +5.83], §75). A large gap, like Qwen4's 25 points,
reads the same under either rule; a call near a tie is where v6 is weakest.
Card sampling doubles code repeat noise, which the paired interval counts.
`presence_penalty` cannot be applied on oMLX's MTP path (§72), so MTP models
run their card less the penalty.

**Decided with it.** `py-diff` stays as written, so the gemma `coder` verdict
(§73) is final: blocked, the 8-bit keeps `coder`. Qwen4 for `long` is opened
as a trial (backlog A19) with its eviction cost stated. Whether `long` itself
refuses prompts near its window, as the benchmark entry did (§75), is to be
measured (`bench/long_limit_probe.py`, backlog C10).

## 77. `long` becomes a quality role

Decided by the owner 2026-12-13, with the Qwen4 trial for `long` (backlog
A19). `long` was a speed role: non-inferior on the long test, then 1.15×
faster at 262k or a longer verified window. That form stood in for a quality
reading the long test could not give: up to v5 it could show a large loss
and not non-inferiority within 2 points (METHOD Open 2). v6 can: a tie
between two-run arms reads about ±1.5, and it separates two models by 25
points (§75). So `long` now decides as `coder` and `reasoner` do: v6's pooled
paired difference against δ = 2, tie-breaks inside it, speed a tie-break.

What changes with it:
- **The gate.** A candidate that fails the gate beside the lineup may still
  be served on demand: a `long` request loads it and evicts what it must,
  and the evicted models reload on their next request. The card measures
  the swap (cold load and first 262k answer, the evicted models' first
  answers after) and the owner accepts the cost or not. The other roles keep
  the gate as written.
- **The bar** is the 8-bit's two v6 runs (§75).

Unchanged: retrieval at every length served stays a secondary check.

## 78. Qwen4 takes `long`, served on demand

Run 2026-12-14 (backlog A19, card `docs/challenges/2026-12-13-qwen4-long-v6.md`),
long test v6, A B B A in one session (`bench/a19_long.sh`, 09:50–17:28),
oMLX 0.8.6rc2, the 8-bit on Splash 1.7.6. Adopted by the owner the same day.

| arm | 131k | 262k | control | capped answers |
|---|---|---|---|---|
| the 8-bit, run a | 57.0% | 49.4% | 70.7% | 187 / 2,775 |
| the 8-bit, run b | 59.7% | 52.8% | 70.4% | 166 / 2,775 |
| Qwen4-35B-A3B oQ4e, run a | 81.5% | 77.2% | 87.6% | 2 / 2,775 |
| Qwen4, run b | 82.2% | 78.1% | 88.0% | 0 / 2,775 |

**Qwen4 − the 8-bit, each model's mean over its two runs, 1,850 paired:
+25.03 [+22.71, +27.34].** 131k +23.51 [+20.23, +26.80], 262k +26.54
[+23.27, +29.81]. With every question either model capped in any run dropped
(275), +19.68 [+17.21, +22.16]. Better, by more than ten times δ. The screen
(§75) read +25.57 on rc1.

v6's tests on these runs: 2 to 5 pass. **Test 1 fails for the 8-bit:** run
b − run a +3.03 [+0.84, +5.21] (131k +2.70, 262k +3.35). Qwen4 passes,
+0.76 [−0.53, +2.05]. On 2026-12-11 the 8-bit's retest read +1.57 [−0.53,
+3.66], the same sign; over the four 8-bit runs, run b − run a is +2.30
[+0.76, +3.83]. In both sessions run a was the first after a LiteLLM
restart and run b followed Qwen4's runs and a lineup reload. The cause is
not known (backlog D12). A drift of 2–3 points in the incumbent cannot close
a 25-point separation; it does mean a near-tie against the 8-bit on v6 is not
readable until the drift is explained.

**The engine change.** oMLX went from 0.8.6rc1 to rc2 before the session
(the vendor would have forced it); Splash was pinned (backlog B8). Today's
runs against the 2026-12-11 runs, each model's mean: the 8-bit +0.95
[−0.62, +2.51], Qwen4 +0.41 [−0.53, +1.34]. Neither moved measurably.

**Retrieval:** Qwen4 through `q4-long` passes all five depths and the
multi-hop question at 131k and 262k (`results/longctx_a19_q4.json`).

**The swap** from the shipped lineup (`bench/a19_swap.py`,
`results/a19_swap.json`; one measurement each, the gateway stopped):

| request | time | loaded after |
|---|---|---|
| `long` at 262k, Qwen4 not loaded, nothing cached | 68.3 s (load 10.9, prefill 57.0) | the 8-bit, Qwen4 |
| then `fast` | 7.6 s | Qwen4, gemma |
| then embed | 0.4 s | embed, Qwen4, gemma |
| then `coder` | 14.2 s | embed, the 8-bit |

A cold 262k answer on Qwen4 including its load is faster than the 8-bit's
own cold 262k prefill (about 12 minutes). The cost falls on the other roles:
loading Qwen4 evicts gemma and embed/rerank, and the next `fast` or `coder`
request evicts in turn, each losing its in-memory prompt cache. The first
measurement in the night script read 13 s: its prompt was the retrieval
check's, served from the SSD cache. That script's embed call also lacked the
key (`results/a19_swap_first.json`, not used).
Which models a Qwen4 load evicts varies: the first measurement kept the
8-bit, embed and rerank and evicted gemma; the re-measurement kept the
8-bit; the first live `long` request after adoption (5.8 s with the load)
kept gemma and evicted the 8-bit, embed and rerank. Assumed to follow
recency of use, not measured.

**Also seen:** in the first start that morning, on rc1, the 8-bit's Splash
process (up seven hours) was short of memory for its cache restore points
and re-prefilled every 131k answer (about 5 minutes each); a fresh process
fixed it. Those answers were set aside.

What changed on adoption:
- `long` routes to `Qwen4-35B-A3B-oQ4e-mtp:q4-long` through the queue;
  `q4-long`'s cap is 262,144; `trust_remote_code` stays on for that build.
  The 8-bit's `qwen-long` stays served, with no alias.
- The quick doctor checks `long` in the config while Qwen4 is not loaded:
  its 6-hourly request would otherwise load Qwen4 and evict the lineup.
- `long`'s bar is Qwen4's two runs here; the next candidate runs twice
  against them.
