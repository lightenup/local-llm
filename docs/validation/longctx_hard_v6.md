# Validation: long test v6

*Drafted 2026-12-11 for the owner's approval, before any v6 run. Once
approved it is committed before the runs start, and nothing here changes
after the results are in. The results go to a FINDINGS section; the owner
decides whether v6 becomes the `long` role's version.*

## What v6 changes from v5

- **Each model at its vendor card's sampling, through the served chain**
  (backlog D11). Questions go through a LiteLLM benchmark entry
  (`bench-qwen-long`, `bench-q4-long`) to the model's long profile, straight
  to oMLX. The request carries no sampling fields; the profile's
  `force_sampling` decides. v5 asked the bare model at temperature 0. Both
  arms are thinking off at the Qwen non-thinking set: 0.7 / 0.80 / 20 with
  `presence_penalty` 1.5 for the 8-bit on Splash. Qwen4's profile leaves the
  penalty out, because oMLX's MTP path ignores it (§72).
- **An answer stopped at the 512-token cap scores wrong,** as in the accuracy
  suites. v5 read the whole of a capped reply, so a narration cut off
  mid-scan could still be credited with whatever it last named. In v5, 7% of
  the 8-bit's answers were capped (§69).
- **Two runs per model.** A comparison reads each model's mean over its two
  runs, question by question.
- **Tests 1, 3 and 4 redefined** (below). Test 3 now reads resolution at a
  near-tie, where a decision is made. v5's test 3 read it at a 24-point gap,
  where discordance is at its largest; there it failed by 0.1 points while
  separating the two models by 20.
- **Unchanged:** v5's questions (same seed and generator, 925 per length,
  1,850 paired across 131k and 262k), the `Answer:` line, the control and the
  512-token budget.

Save-and-resume (`--resume`) is new in the harness, after the greedy v5 run
stopped partway and left nothing. It changes no answer.

## Sizing

The sampled v5 retest is the forecast: the 8-bit at 0.6, the same questions,
run b − run a **+0.92 [−1.32, +3.16]** over 1,850 paired, a half-width of
2.24. At a tie, two arms of one run each give that half-width. Each model's
mean over two runs halves the repeat variance, so a tie between two-run arms
reads about 2.24 / √2 = **1.58**. That is the half-width a decision against
D10's δ = 2 needs: a true tie can then show equivalence.

Twice the questions would give the same 1.58 at a tie. It would cost two
more 8-bit runs (5–8 h), which do not fit a night. Two runs per model cost
nothing extra for the 8-bit, whose runs a and b the retest needs anyway, and
about an hour for Qwen4. Between two different models, more questions would
also cut the variance that comes from the questions themselves, and repeat
runs do not. Test 3 therefore states its reading as a tie's half-width, not a
general one.

The cost later: a candidate runs twice, against the 8-bit's two stored runs.
That is about 1.5–2 h for a Qwen4-speed model and 5–8 h for an 8-bit-speed
one.

## Runs

`bench/longctx_v6.sh`, one night, the homelab gateway off, in A B B A order:

| run | label | lineup | wall time, estimated from v5 |
|---|---|---|---|
| the 8-bit, run a | `longhard_v6_8bit_a` | shipped lineup loaded, as v5 | 2 h 40 m – 3 h 50 m |
| Qwen4-35B-A3B oQ4e, run a | `longhard_v6_q4_a` | Qwen4 alone, `trust_remote_code` on for the runs only, `q4-long` uncapped | 45–60 m |
| Qwen4, run b | `longhard_v6_q4_b` | the same | 45–60 m |
| the 8-bit, run b | `longhard_v6_8bit_b` | lineup restored | 2 h 40 m – 3 h 50 m |

The time estimates come from v5's sampled runs. v5's 8-bit runs took 3 h 50 m
and 2 h 40 m, with 262k alone at 2 h 55 m and 1 h 46 m. Qwen4 took 45 minutes
at temperature 0. The greedy v5 8-bit run read 131k in 17 minutes against the
sampled run's 47, so the narration is what costs time. Total: about 7.5–10 h
including model swaps. Started at 22:00, it ends between 05:30 and 08:00.

Qwen4 cannot sit beside the lineup: it failed that gate, evicting gemma and
embed/rerank (§66). It therefore runs alone, as in v5 and the Qwen4 trial.
The script unloads everything, sets `trust_remote_code` on the oQ4e (off
since the trial), applies the `qwen4` profile set with `q4-long` at the card,
and lifts its cap. Its exit trap reverses all of that and restores the
shipped lineup. The created `q4-*` profiles stay registered. No client
reaches them: only the `bench` group has an entry for `q4-long`.

## Criteria

v6 passes only if every one holds. `python3 bench/longctx_hard_validate.py v6`
computes them.

| # | test | passes when |
|---|---|---|
| 1 | retest | for each model, run b − run a, paired over both lengths: the 95% interval contains 0 |
| 2 | control | for each run, the control's share correct is at or above each length's share. A kind scoring more than 2 standard errors above its own control is listed and read length against length, not against the control; it does not fail the test |
| 3 | resolution at a near-tie | for each model, the half-width of run b − run a divided by √2, the half-width of a tie between two-run arms, is at most 2.0 points |
| 4 | capped answers | the Qwen4 − 8-bit reading of test 5 is the same with every question either model capped in any run dropped |
| 5 | separation | Qwen4 − 8-bit, each model's mean over its two runs, paired over both lengths: the 95% interval excludes 0 |

Why each test changed from v5:
- **1:** v5 asked for the interval to contain 0 *and* lie within ±2.5. That
  mixed drift with width, so a sampled retest centred at +0.92 failed on its
  centre. Drift is tested here, width in test 3.
- **3:** see "What v6 changes". The limit 2.0 is D10's margin: at a true tie
  the instrument must be able to read equivalence.
- **4:** v5 capped the 8-bit's answers at 7% against a 1% limit, and that
  limit measured the model's narration, not the instrument. Capped answers
  now score wrong. The test asks whether they change the reading.
- **5 (new):** the test exists to prefer a model (METHOD Open 2). v5 put
  Qwen4 24 points ahead, with the 8-bit sampled and Qwen4 greedy; under v6
  both are sampled.

Reported, not tested:
- the repeat agreement per model;
- each run's capped rate and answer-line rate;
- scores by kind and depth;
- list recall;
- the time per run;
- the served profile at run time (each result's `profile`).

## What follows

- **All pass:** v6 is proposed as the `long` role's version, replacing v3.
  The 8-bit's runs a and b become the bar, and a candidate runs twice.
- **Any fails:** v6 stays a draft, v3 decides, and the failure is recorded
  with its cause.
