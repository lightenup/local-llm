# How models are evaluated here

This page states the method as it is practised now. It collects rules that
grew one finding at a time and were written down only where they arose.
[FINDINGS.md](FINDINGS.md) is the record and is cited as §N. The adopted
procedure is backlog D3 and D9 in [backlog.md](backlog.md). Where this page
and a FINDINGS section disagree, the section wins and this page is wrong.

Open weaknesses are listed in [Open](#open), not fixed here.

## The gate order

Run in order, stop at the first failure (backlog D3). Each step is cheaper
than the next one.

| step | what | cost | stops a candidate when |
|---|---|---|---|
| 0 | KL against bf16, for another build of a model already in the lineup (§57, D9) | ~6 min per build once a bf16 reference is cached | mean KL ≥ 0.27 or top-1 agreement ≤ 90% |
| 1 | Read the omlx.ai leaderboard (§28) | free | rarely on its own: board scores are configuration reports |
| 2 | Compute what the suite can detect (§28, §29) | free | the expected gap is smaller than the interval the suites can reach ([Deciding](#deciding)) |
| 3 | Gate: it loads, its real resident cost, and a realistic prompt with the lineup still loaded (`bench/candidate_gate.py`, §27) | ~10 min | it fails to serve, or the lineup goes down with it |
| 4 | Check `completion_tokens` on every throughput number (§27) | free | a rate computed over a handful of tokens |
| 5 | Suites for the role it competes for (below), read by [Deciding](#deciding) | hours to nights | worse, or inconclusive with no way to resolve it |

A KL result between the two thresholds (0.11–0.27) runs the suites and adds
a row to §57's table. At or below 0.11 with top-1 at or above 95%, the
suites run expecting equivalence, and the tie-breaks decide.

## Instruments

| instrument | measures | run settings | resolves |
|---|---|---|---|
| accuracy suites (`bench/accuracy.py`) | right or wrong per question, from oMLX's bundled harness | 500 questions per suite, batch 8, temperature 0, thinking off unless the run says otherwise | paired, at 500: mmlu_pro ~2.9 points (§29), livecodebench ~3.6–4.1 (§30). Unpaired, against a board score: 8.7 at 500, 6.0 on all 1,054 (§28) |
| `bench/paired_compare.py` | the paired difference with its 95% interval and the [Deciding](#deciding) verdict; McNemar and Holm-adjusted per-suite p beside it | no GPU, stored runs | the interval's half-width: ±0.3–1.7 points between near-identical builds, ±2–2.6 between distinct models, at 1,000–2,500 questions |
| taskbench (`bench/taskbench.py`) | this stack's jobs, each with a deterministic verifier: diagrams, tool calls, two-turn tool use, Python | 44 tasks × 5 repeats, through LiteLLM roles or profiles | a large regression only; saturated, and only `toolcall` discriminates (§31). Deterministic flips (one arm passes every attempt, the other none) are reported per task |
| long context (`bench/longctx_quality.py`) | needle retrieval over length and depth, and a multi-hop question per length | through the role's profile, usually at 131k and 262k | pass or fail; the 8-bit is at the ceiling |
| KL (`bench/kld.py`) | distance of a build's next-token predictions from bf16 | in-process on MLX over 220,537 tokens, so it measures weights, not the served engine (§57) | ranks builds of one checkpoint; five points of calibration |
| throughput (`bench/throughput.py`) | prefill and decode by prompt length and concurrency | single stream and batch; the engine is recorded with the result | noisy beside the live stack (backlog B7) |
| coexistence (`bench/coexist.py`) | alternating calls across models that must stay resident | 3 rounds of 16k | evictions count; zero is the bar |

## Benchmarks per role

One row per LiteLLM role, the names clients call. What each role is for is
its contract on the dashboard's roles strip; which model holds it is there too.
The role's served profile decides what a candidate has to match. Bars are the
incumbent's numbers on the engine it is served on.

| role | decides it | the bar | settings |
|---|---|---|---|
| `coder` | paired livecodebench, humaneval and mbpp at 500; taskbench through the profile, all five sub-suites, diagrams included | livecodebench 83.4, humaneval 92.7, mbpp 79.4; taskbench code 214/220 (Splash 1.7.3, §52) | suites thinking off at temperature 0; the profile samples at 0.7 |
| `reasoner` | paired mmlu_pro and gsm8k at 500; mathqa is left out (§29) | mmlu_pro 64.4, gsm8k 94.0 (§52) | suites thinking off; the profile thinks with an 8,192-token budget (§8). See [Open](#open) |
| `fast` | taskbench through the profile, all five sub-suites; single-stream and batch throughput. The quality model's `qwen-agent` profile scores 218/220 there (§52) | livecodebench 91.0 (§41, §54); taskbench 191/220 (§41) | through the profile; speed weighs as much as quality here |
| `long` | retrieval at 131k and 262k | 5/5 and multi-hop at 262k, 693 s cold (§53) | thinking off, temperature 0.3, the window the profile serves |
| `embed`, `rerank` | none | | |

For every role, whatever else it runs:

- the gate (step 3), with the lineup it would join;
- the general and safety suites as a regression check (backlog A11);
- profiles verified on the served engine (`profiles/apply.py --verify-only`),
  and temperature 0 repeating and temperature 1 varying (§39, §50).

## Deciding

A p value says whether a difference is detectable. Between near-identical
builds it says "no" almost every time, and "no significant difference" is no
decision: 16 of the 26 paired comparisons up to §59 ended that way. Read again
against a margin, 11 of those 16 were equivalent within 2 points and 5 were
inconclusive. So the verdict is the interval, not the p value.

**The rule.** One primary comparison per role, fixed before the round runs:
the pooled paired difference on the suites that decide the role (below),
B minus A in points, with its 95% interval. With a margin δ = 2 points:

| the interval | verdict | next |
|---|---|---|
| wholly above +δ | better | adopt, if the secondary checks pass |
| wholly below −δ | worse | close |
| wholly inside ±δ | equivalent | the tie-breaks decide |
| anything else | inconclusive | more questions if the suite has them; otherwise keep the incumbent |

**Tie-breaks**, in this order, first difference wins:

1. Deterministic taskbench flips: a task one model passes on every attempt
   and the other on none (§59's `hschema-nested`).
2. KL against bf16, between builds of one checkpoint only (§57).
3. Resident memory.
4. Prefill, then decode, on the role's profile.

**Secondary checks.** Per-suite p values are Holm-adjusted, so a candidate
tested on seven suites does not get seven chances at p < 0.05. A secondary
loss that survives the adjustment blocks adoption; a secondary gain does not
earn it.

**Same night.** Both arms of a deciding comparison run in the same session,
interleaved where the plan allows. A stored arm screens a candidate and does
not decide it: a repeat on Splash flips 0.7% of reason answers (§45) and 5%
of code answers (§59), enough to move a 1–2 point result. On 2026-12-01 half
of a stored code lead was the incumbent's own drift (§59). `paired_compare.py` and `taskbench.py compare` flag arms
more than 24 hours apart; accuracy results carry a timestamp from 2026-12-01.

**Resolution.** Halving the interval takes four times the questions. At 20%
discordance a ±1-point interval needs about 7,700 questions, which only
mmlu_pro has (12,032); the code suites together stop near 1,700. An
inconclusive result on code is therefore usually final.

Method: Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640)
(2024); Dutta et al., [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141)
(2024) for why per-item flips matter where totals tie.

## Reading a result

- **Adoption.** The candidate is better on the role's primary comparison, or
  equivalent and ahead on the tie-breaks, with no secondary loss that survives
  Holm and no taskbench regression ([Deciding](#deciding)).
- **Same engine, same harness.** Compare runs taken on the same engine and
  the same oMLX harness. oMLX 0.7.1rc1 re-prompted 216 livecodebench
  problems, so older livecodebench scores compare on the 284 stdin problems
  only (§41).
- **Splash has a noise floor.** A repeat on Splash flips 0.7% of reason
  answers (§45) and 5% of code answers (§59). MLX at temperature 0 flips none (§14).
- **Capped answers are wrong.** An answer that hits the token cap is scored
  wrong, and the count is reported with the score (§42).
- **Board scores are configuration reports.** Check `specprefill_enabled`,
  `repetition_penalty`, `reasoning_parser` and `enable_thinking` before
  believing one (§28).
- **Enabling is not evidence.** A setting that raises no error is not on until
  a measurement shows it (§24).

## Running beside the live stack

- Heavy in-process work (a bf16 pass, `bench/kld.py`) runs with oMLX's models
  unloaded and the queue quiet. A process holding tens of GB beside oMLX
  shrinks its admission target and makes it evict the lineup (§57).
- A burst of three probe requests reaches llm_queue every ~5 minutes and can
  land inside a timing run (backlog B7). Accuracy is unaffected.
- oMLX caches a failed load until a reload. Every round ends with an `EXIT`
  trap that reloads the lineup, re-applies the shipped variant and profiles
  and runs the quick doctor.
- Record the oMLX and Splash versions with every result.

## Open

Known weaknesses of the method, to be settled before they decide a role:

1. **The reason suites do not test the `reasoner` role as served.** They run
   thinking off; the role thinks with an 8,192-token budget. Paired runs
   with thinking on exist (§59, §65); they should become the role's primary
   comparison. §65 shows why it matters: a candidate 3 points behind with
   thinking off led by 1.5 with it on.
2. **The long-context test cannot prefer a model.** The 8-bit is at the
   ceiling, so retrieval can only reject a candidate. `bench/longctx_hard.py`
   (§65) counts and combines many facts and sits mid-scale (4–6 of 10), but
   ten questions per length are too few to separate close models; it needs
   more questions per haystack before it can decide a role.
3. **taskbench is saturated** for the agent roles (§31).
4. **KL has five points of calibration and no interval.** Nothing is
   calibrated between 0.11 and 0.27, and `bench/kld.py` reports no
   uncertainty, so a tie between two builds is a judgement.
5. **KL across checkpoints** (a fine-tune against its base's bf16) measures
   how far training moved the model. It is not a quality ranking and has no
   thresholds.
6. **`embed` and `rerank` have no benchmark.**
7. **No tool-schema suite.** Builds differ where agents call tools with
   nested arguments (§59), and taskbench's `toolcall` has too few such tasks
   to decide anything beyond a deterministic flip.
8. **The deterministic-flip tie-break is brittle.** One lucky pass removes a
   task from it (§59's `hschema-nested`, 1/10 against 10/10 over two
   sessions). A per-task exact test pooled over sessions would be sturdier.
9. **Contract failures do not block a `coder` candidate.** Taskbench blocks
   only on a significant loss, and deterministic flips act only after
   equivalence, so a candidate better on the suites but repeatedly breaking
   return-type contracts would pass (§61, backlog D10).
10. **The interval is a normal approximation.** With very few discordant
   questions it is too narrow; an exact or Bayesian interval would be safer
   for small sets.
