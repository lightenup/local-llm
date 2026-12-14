# How models are evaluated here

This page states the method as it is practised now. It collects rules that
grew one finding at a time and were written down only where they arose.
[FINDINGS.md](FINDINGS.md) is the record and is cited as §N. The adopted
procedure is backlog D3 and D9 in [backlog.md](backlog.md). Where this page
and a FINDINGS section disagree, the section wins and this page is wrong.

Open weaknesses are listed in [Open](#open), not fixed here.
Short names for every § section, backlog item and open weakness are in
[NAMES.md](NAMES.md).

## The process

1. **Find a candidate.** The model scout flags new builds (`docs/SCOUT.md`);
   the owner picks one and a backlog item records it.
2. **Gate it.** The cheap checks in [The gate order](#the-gate-order), steps
   0–4, stop at the first failure.
3. **Screen it against every role.** A short run per role in the shape the
   role is served ([Screening](#screening)). It says which roles the
   candidate could take; it decides none.
4. **Write a challenge card per role it could take, before running.**
   [`docs/challenges/TEMPLATE.md`](challenges/TEMPLATE.md): the role spec's
   primary comparison and verdict type, the number of questions and the gap
   they can detect, the engine and mode as served, and any substitute for a
   check that cannot run. Nothing on the card changes after the first result.
5. **Run the card, both arms in one session**, and read it by
   [Deciding](#deciding).
6. **Record it.** The card's result section, a FINDINGS section, the backlog
   item, the dashboard card, and a name in [NAMES.md](NAMES.md).

The [role specs](#role-specs) are the only authority on what decides a role.
A backlog plan or a card may add checks; it may not replace the primary
comparison or change the verdict type.

The whole path. One pass from the screen down runs per role that survives
the screen; how a card's result becomes a verdict is the decision tree under
[Deciding](#deciding).

```mermaid
flowchart TD
    accTitle: How a candidate challenges a role
    accDescr: The scout flags a build, the owner picks it, it passes the gate, it is screened against every role, and each role it could take gets a challenge card that is run and then decided and recorded.
    S(Scout flags a build) --> P{Owner picks it?}
    P -- no --> X1(Not evaluated)
    P -- yes --> G{"Gate: loads, real memory,<br/>serves 16k beside the lineup?"}
    G -- fail --> X2(Closed at the gate)
    G -- pass --> SC["Screen every role<br/>in its served shape"]
    SC --> W{"Within 5 points of the<br/>incumbent, or ahead?"}
    W -- no --> X3(Screened out for that role)
    W -- yes --> C["Write the challenge card<br/>and freeze it"]
    C --> R["Run the card:<br/>both arms, one session"]
    R --> V{{"Verdict by role type<br/>(decision tree, Deciding)"}}
    V --> REC["Record: card result, FINDINGS,<br/>backlog, dashboard, short name"]
```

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
| accuracy suites (`bench/accuracy.py`, v2; thinking on v3) | right or wrong per question, from oMLX's bundled harness | 500 questions per suite, batch 8, each arm through its LiteLLM benchmark entry (`--litellm bench-…`) at the served profile's sampling, the vendor card's (§72, §76); thinking off unless the role thinks. Greedy runs (v1, thinking v2) are for screening against stored arms only | paired, at 1,164 code questions about ±2.0 between two models; a repeat of one model at card sampling flips 11.6% of code answers and 4% or fewer of reason answers (§74). Unpaired, against a board score: 8.7 at 500, 6.0 on all 1,054 (§28) |
| `bench/paired_compare.py` | the paired difference with its 95% interval and the [Deciding](#deciding) verdict; McNemar and Holm-adjusted per-suite p beside it | no GPU, stored runs | the interval's half-width: ±0.3–1.7 points between near-identical builds, ±2–2.6 between distinct models, at 1,000–2,500 questions |
| taskbench (`bench/taskbench.py`) | this stack's jobs, each with a deterministic verifier: diagrams, tool calls, two-turn tool use, Python | 44 tasks × 5 repeats, through LiteLLM roles or profiles | a large regression only; saturated, and only `toolcall` discriminates (§31). Deterministic flips (one arm passes every attempt, the other none) are reported per task |
| long context (`bench/longctx_quality.py`) | needle retrieval over length and depth, and a multi-hop question per length | through the role's profile, usually at 131k and 262k | pass or fail; the 8-bit is at the ceiling |
| KL (`bench/kld.py`) | distance of a build's next-token predictions from bf16 | in-process on MLX over 220,537 tokens, so it measures weights, not the served engine (§57) | ranks builds of one checkpoint; five points of calibration |
| throughput (`bench/throughput.py`) | prefill and decode by prompt length and concurrency | single stream and batch; the engine is recorded with the result | noisy beside the live stack (backlog B7) |
| tool-schema suite (`bench/toolschema.py`) | tool calls with nested arguments: schema-valid and saying what the prompt asked, 40 plain and 20 harder tasks over eight agent-shaped tools | 5 repeats, through the role's profile; results in taskbench's format, so `taskbench.py compare` pairs them | a regression guard: gemma-26B 60/60 and the 8-bit 59/60 on a first pass (2026-12-06), so it catches a build that breaks tool shapes, not a better one |
| `fast` jobs (`bench/fastbench.py`) | the `fast` contract's jobs on generated material: where things are defined and who calls whom in a 12-file repository, diff summaries, session compaction, titles; each checkable fact is one item | through the role's profile, 5 repeats; taskbench's result format, so `taskbench.py compare` pairs it and prints the interval and the non-inferiority reading | gemma-26B 135/148 and the 8-bit 137/148 on one pass (2026-12-06): near the ceiling, which suits non-inferiority; diff summaries saturate, exploration and compaction carry the signal |
| long-context reasoning (`bench/longctx_hard.py`, v6) | 925 questions per length that count, list and chain facts spread through the window, each answered on a final `Answer:` line; no arithmetic (§67, §69) | through the role's LiteLLM benchmark entry at the vendor card's non-thinking sampling; 512-token answers, a capped answer scores wrong; three haystacks per length, prefix cache reused; a facts-only control per run; **two runs per model**, read as each model's mean | validated 2026-12-12 against pre-registered criteria (§75): a tie between two-run arms reads about ±1.5 on 1,850 paired questions; on v5's stricter rules it would fail 2 of 4 (§76) |
| coexistence (`bench/coexist.py`) | alternating calls across models that must stay resident | 3 rounds of 16k | evictions count; zero is the bar |

## Role specs

One spec per LiteLLM role. The contract is the role's `description` in
`proxy/litellm-config.yaml`; the spec turns it into what is measured. A
candidate is measured the way the role is served: the role's profile, its
thinking setting, its engine. Bars are the incumbent's latest numbers.

**Quality roles** decide by the quality verdict: better, or equivalent and
ahead on the tie-breaks. **Speed roles** decide by non-inferiority: quality no
worse than the margin on the role's own tasks, and faster by the role's speed
threshold, without evicting anything. See [Deciding](#deciding).

| role | contract, short | served as | primary comparison | verdict type | speed and memory | secondary checks |
|---|---|---|---|---|---|---|
| `coder` | write and edit code; quality first | 8-bit, `qwen-code`, thinking off | humaneval, mbpp, livecodebench at 500, pooled, each arm at its card's sampling (`--litellm`) | quality | tie-break only | taskbench code and the tool-schema suite: a task the incumbent passes on every attempt and the candidate fails on every attempt blocks, whatever the p-value (decided 2026-12-11, Open 9) |
| `reasoner` | hard reasoning and planning; thinks with a capped budget | 8-bit, `qwen-reason`, thinking on, 8,192-token thinking budget | mmlu_pro and gsm8k at 500, **thinking on**, at the card's thinking sampling (`--litellm`), answer budget 32,768 (`accuracy.py --max-tokens 32768`), capped answers reported per arm; more mmlu_pro if inconclusive | quality | tie-break only | the same suites thinking off (a candidate must not collapse when `reasoner` spills to `long`) |
| `fast` | high-volume exploring, summaries, titles, tool steps; tool calls must be right; stays resident | gemma-26B-A4B, `g4m-agent`, thinking off | `bench/fastbench.py` (exploration, diff summaries, compaction, titles; about 150 checkable items), 5 repeats, paired per attempt; interval about ±1.5 points | speed (non-inferiority) | end to end at least **1.15×** the incumbent on the role's shape (16k prompt to 512 tokens), and the gate passes beside the lineup | taskbench agent and code; code and reason suites thinking off: a loss beyond **5 points** blocks; tool-schema suite as for `coder` |
| `long` | whole-repository and long-document reads, to the full window | Qwen4-35B-A3B oQ4e, `q4-long`, thinking off, served on demand (since 2026-12-14, §78) | `bench/longctx_hard.py` v6 at 131k and 262k, two runs per model at the card's sampling, 1,850 paired questions | quality (since 2026-12-13, §77) | tie-break only. A candidate that fails the gate beside the lineup may be served on demand, evicting what it must; the card measures the swap (cold load, first 262k answer, the evicted models' return) and the owner accepts the cost or not | retrieval passes at every length served (`bench/longctx_quality.py`) |
| `embed`, `rerank` | retrieval support; small, stays loaded | Qwen3 0.6B pair | none yet (Open 6) | | | |

For every role, whatever else it runs:

- the gate (step 3), with the lineup it would join;
- the general and safety suites as a regression check (backlog A11);
- profiles verified on the served engine (`profiles/apply.py --verify-only`),
  and temperature 0 repeating and temperature 1 varying (§39, §50).

The 1.15× speed threshold and the 5-point secondary margin are first values,
set 2026-12-06; they change only by a FINDINGS section that argues the new
number.

**Bars, latest** (at card sampling since 2026-12-12, §76): `coder` humaneval
92.7 / 93.3, mbpp 78.4 / 81.6, livecodebench 82.4 / 82.8, pooled 82.1 / 83.8
over two runs; taskbench code 209/220, tool-schema 295/300 (§73, §74).
`reasoner` thinking on with a 32,768-token budget: mmlu_pro 85.4, gsm8k 97.0
(§74; greedy it read 85.0 and 97.4, §66). `fast` fastbench 682/740 at 5 repeats, tool-schema 300/300,
16k to 512 tokens in 12.1–12.4 s warm (§66). `long` retrieval 10/10 at 131k
and 262k, cold 262k prefill 697–740 s (§63, §66); `longctx_hard` v6, two runs: 54.8
/ 57.8% at 131k, 51.1 / 51.2% at 262k, control 70.3 / 70.1% (§75).

## Screening

Before any card, the candidate runs one cut-down check per role, in the role's
served shape, beside the lineup it would join: reason at 200 questions with
thinking on, code at 200 with thinking off, taskbench agent at one repeat,
`longctx_hard` at 131k. Each result is read against the incumbent's stored
numbers. A role where the candidate is within 5 points, or ahead, gets a
challenge card; the others are recorded as screened out, with the numbers.
About two hours. A screen never decides a role: stored arms and 200 questions
are too coarse (Deciding, "Same night"). Results the candidate already has
in the role's served shape may stand in for a screen run: the Qwen4 trial
screened `coder` from its thinking-off code runs and `reasoner` from §65's
thinking-on run (§66).

## When a check cannot run

A gate step or instrument that does not apply to a candidate (no bf16
reference, an architecture `bench/kld.py` cannot load, an engine that refuses
the build) is recorded as not applicable, with the reason. A substitute is
allowed only if the challenge card names it before the run; a substitute
chosen afterwards is a screen, not a decision.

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

The decision tree for one card, quality roles on the left and speed roles on
the right:

```mermaid
flowchart TD
    accTitle: How a challenge card's result becomes a verdict
    accDescr: Quality roles compare the interval with plus or minus two points, with tie-breaks inside and one more-questions run when the interval crosses a bound. The speed role needs the interval's lower end above minus two, the speed threshold, and the secondary checks.
    T{Role type} -- "quality: coder, reasoner, long" --> Q{"Interval against ±2 points"}
    T -- "speed: fast" --> N{"Lower end above −2?"}
    Q -- "above +2" --> QS{"Secondary<br/>checks pass?"}
    Q -- "inside ±2" --> TB{Ahead on the tie-breaks?}
    Q -- "below −2" --> QK1(Incumbent keeps it)
    Q -- "crosses a bound" --> M{"First run, and the suite<br/>has more questions?"}
    M -- yes --> MA["Card addendum, one more<br/>run, pooled: read again"]
    M -- no --> QK2(Incumbent keeps it)
    TB -- yes --> QS
    TB -- no --> QK3(Incumbent keeps it)
    QS -- yes --> QA(Candidate takes the role)
    QS -- no --> QK4(Incumbent keeps it)
    N -- no --> SK1(Incumbent keeps it)
    N -- yes --> F{"At least 1.15× faster?"}
    F -- no --> SK2(Incumbent keeps it)
    F -- yes --> SS{"Secondary<br/>checks pass?"}
    SS -- yes --> SA(Candidate takes the role)
    SS -- no --> SK3(Incumbent keeps it)
```

**More questions, once.** An inconclusive first run may get one further run,
recorded as an addendum on its challenge card before it starts: the suite,
the size, the order (reversed from the first run, so drift falls on both
arms) and the pooled comparison it feeds. `bench/pool_paired.py` pools the
runs by question id, each question counted once from the first run that has
it, because oMLX's fixed-seed samples of different sizes overlap only in
part. Still inconclusive after that, the incumbent keeps the role.

**Speed roles** (`fast`; `long` until 2026-12-13, §77) read the same interval differently. The
candidate is **non-inferior** when the interval's lower end is above −δ. It
is adopted when it is non-inferior, meets the role's speed threshold, passes
the gate beside the lineup, and has no secondary loss beyond the role's
secondary margin. Non-inferior but not fast enough, or fast but with a lower
end at or below −δ, keeps the incumbent.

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

**Same benchmark version.** Every benchmark has a version
(`bench/versions.py`; histories in [BENCHMARKS.md](BENCHMARKS.md)), and every
result is stamped with it. A deciding comparison uses one version on both
arms; the comparison tools print a VERSION warning otherwise. Bump a version
whenever a change could move a score. What each model has been run on, by
version, and who holds each role is the generated [ledger](LEDGER.md).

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
  At card sampling a repeat flips 11.6% of code answers (§74): the paired
  interval counts these, so read it, not the raw score difference.
- **Capped answers are wrong.** An answer that hits the token cap is scored
  wrong, and the count is reported with the score (§42). `paired_compare.py`
  prints both arms' capped counts and warns when they differ by more than 1%
  of the questions. oMLX's harness cuts a thinking answer off at 8,192 tokens,
  where the served `reasoner` stops thinking at its budget and still answers,
  so the harness penalises long thinkers in a way service does not: §65's
  thinking-on "lead" was 50 capped answers against 17, and on the questions
  both models finished the incumbent was ahead. Thinking runs use a 32,768
  answer budget.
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
- A candidate's trial profiles (`q4-*` and the like) have no LiteLLM route, so
  taskbench, the tool-schema suite and fastbench reach them through llm_queue
  directly: `PROXY_BASE=http://127.0.0.1:8001` and `PROXY_KEY` set to oMLX's
  key. Through LiteLLM every request fails, and a 0/148 is that, not the
  model (§66).
- The homelab gateway's probes load lineup models mid-run; stop it for a
  deciding run (§65).
- **One engine change at a time, never inside a deciding session.** oMLX and
  Splash versions are fixed for the whole session and written on the card
  before the run; a forced upgrade goes in before the session starts, as the
  only change, and the card says so. A run that crosses an upgrade is void.
  Hold the other engine (`brew pin splash`) so an unrelated upgrade cannot
  move it (§78).
- **Start each arm on a fresh engine process.** A Splash process up for hours
  ran short of memory for its cache restore points and re-prefilled every
  131k answer, about 5 minutes each; a reload fixed it (§78). The night
  scripts unload and reload the lineup before the first run.
- **Measuring a swap** (a role served on demand): time it from the shipped
  lineup with a prompt no cache can serve (a run id at its start; a reused
  prompt read 13 s for a 68 s load and prefill), authenticate every call,
  and record what is loaded after each step rather than assuming the
  eviction: three Qwen4 loads evicted three different sets (§78).

## Challenge cards

Every trial run under this method has a card per role in
[the challenges folder](challenges/), written before its run and filled in
after. On the site this section lists them with their verdicts, each linked
to the card in full.

## Open

Known weaknesses of the method, to be settled before they decide a role:

1. **The reason suites test the reasoner role close to, not as, it is served.**
   Since 2026-12-06 the role's primary comparison runs thinking on with a
   32,768-token answer budget, and capped answers are reported per arm. The
   harness still cannot apply the served 8,192-token thinking budget, after
   which the model stops thinking and answers; an own runner through the
   `qwen-reason` profile would close the gap. §65 showed the cost of the old
   setting: a thinking-on "lead" that was the incumbent's 50 capped answers
   against the candidate's 17.
2. **The long-context test cannot prefer a model.** *Settled 2026-12-12 by
   v6 (§75, §76): two runs per model at card sampling separate the 8-bit and
   Qwen4 by +25.6 [+23.2, +27.9], and a tie reads about ±1.5. The deciding
   session on 2026-12-14 read +25.03 [+22.71, +27.34] and Qwen4 took `long`
   (§78); see 9 for the instrument's open fault. The text below is the
   history.* The 8-bit is at the
   ceiling, so retrieval can only reject a candidate. `bench/longctx_hard.py`
   counts, lists and chains many facts. Version 3 (§67) dropped arithmetic,
   which failed on bare facts, asks at temperature 0, and reads each kind
   against a facts-only control; 190 questions per length give an interval
   of about ±5 points between two models (assumed: ±10 at 49 scaled by the
   square root), and about 1,200 would reach ±2. Until
   then it can show a moderate loss and cannot show non-inferiority within 2.
3. **taskbench is saturated** for the agent roles (§31).
4. **KL has five points of calibration and no interval.** Nothing is
   calibrated between 0.11 and 0.27, and `bench/kld.py` reports no
   uncertainty, so a tie between two builds is a judgement.
5. **KL across checkpoints** (a fine-tune against its base's bf16) measures
   how far training moved the model. It is not a quality ranking and has no
   thresholds.
6. **The embed and rerank roles have no benchmark.**
7. **The tool-schema suite saturates.** `bench/toolschema.py` (60 tasks,
   2026-12-06) catches broken tool shapes like §59's `env` sent as a list,
   but the current models pass nearly all of it, so it guards against
   regressions and cannot prefer a model.
8. **The deterministic-flip tie-break is brittle.** One lucky pass removes a
   task from it (§59's `hschema-nested`, 1/10 against 10/10 over two
   sessions). A per-task exact test pooled over sessions would be sturdier.
9. **The 8-bit drifts between runs on the long test.** Its second v6 run
   beat its first in both sessions: +1.57 [−0.53, +3.66] on 2026-12-11, +3.03
   [+0.84, +5.21] on 2026-12-14, where v6's retest test failed; +2.30
   [+0.76, +3.83] over the four runs. Qwen4 shows none. Until the cause is
   found (backlog D12), a near-tie against the 8-bit on v6 is not readable.
   `long`'s bar is now Qwen4's two runs, which do not drift, so `long`
   decisions are not blocked.
9. **Contract failures do not block a `coder` candidate.** *Settled
   2026-12-11 by the owner:* a taskbench task the incumbent passes on every
   attempt and the candidate fails on every attempt blocks a `coder`
   candidate, whatever the p-value, as the tool-schema suite already did.
   `bench/taskbench.py compare` lists these as deterministic flips. The case
   behind it: the gemma MoE returned a generator where `py-diff` asked for a
   list, 0 of 5, against the 8-bit's 5 of 5 (§41). Occasional failures do not
   block.
10. **The interval is a normal approximation.** With very few discordant
   questions it is too narrow; an exact or Bayesian interval would be safer
   for small sets.
