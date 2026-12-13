# Validation: long test "v4.1" (registry v5)

*Written 2026-12-07, before any v5 run, and committed before the runs start.
Nothing here changes after the results are in. The results go to a FINDINGS
section; the owner decides whether v5 becomes the `long` role's version.*

## What v5 changes from v4 (FINDINGS §68)

- every prompt asks for a final `Answer:` line, and that line is scored. v4
  scored the last item a reply named, which credited Qwen4 on 112 chains
  where it stated a wrong answer first and corrected itself, and failed 43
  of its 72 largest and smallest where it stated the answer and then
  explained. Without the line, the whole reply is read as before; how often
  each model gives the line is reported;
- answers may run to 512 tokens (256 capped 2%);
- no whole-category lists (they failed on the control);
- 192 shipments and 12 depots per haystack, three haystacks: 925 questions
  per length, 1,850 paired across 131k and 262k.

**Amended 2026-12-07 16:45, before any result file was written.** The first
wording, "End your reply with a final line of the form Answer: ...", made the
8-bit reason aloud before every answer: about 10 s an answer against 0.4 s in
v4, which would have stretched a run past 8 hours and changed what is
measured. The run was stopped after 28 control answers. Their pass and fail
lines were in the log; none was tallied or compared. The wording is now
"Reply with one line only, of the form Answer: ...". On 12 control questions
it gave the line every time, in 0.3–1.7 s after the cold prefill. The
criteria are unchanged.

## Runs

Bare models, temperature 0, thinking off, 131k and 262k plus the control, in
this order: the 8-bit (run a), Qwen4-35B-A3B oQ4e (`trust_remote_code` on for
the run only), the 8-bit again (run b). The homelab gateway is off.

**Re-run 2026-12-08, before its results.** The 8-bit's runs a and b were
sampled at 0.6 through `force_sampling` on its base model (FINDINGS §70). The
setting was cleared on 2026-12-08 and greedy decoding was measured: 40 of 40
identical at temperature 0, the same under seeds 1 and 2. The 8-bit runs
again as `longhard_v5g_8bit_a` and `longhard_v5g_8bit_b`. Qwen4's run
`longhard_v5_oq4e` stands, since it ran at temperature 0. The criteria are
unchanged and read with `bench/longctx_hard_validate.py v5g v5`.

**Superseded 2026-12-11, before the greedy re-run finished.** The owner
decided that primary comparisons run at each model's vendor settings through
the served chain (backlog D11), so a greedy validation no longer validates the
instrument that would decide. The greedy run a stopped after 2,236 of 2,775
answers on 2026-12-08 (cause unknown, no oMLX crash); it wrote no result file,
and run b was not started. No verdict is recorded. v6 is designed under the
new rule with its own criteria.

## Criteria

v5 passes only if every one holds.

| # | test | passes when |
|---|---|---|
| 1 | retest | 8-bit run b − run a, paired over both lengths: the 95% interval contains 0 and lies within ±2.5 points |
| 2 | control | for each run, the control's share correct is at or above each length's share. A kind scoring more than 2 standard errors above its own control is listed and read length against length, not against the control; it does not fail the test |
| 3 | resolution | Qwen4 − 8-bit, paired over both lengths, against each 8-bit run: the 95% interval's half-width is at most 2.5 points |
| 4 | answer budget | at most 1% of each run's answers stop at the 512-token cap |

Reported, not tested:
- the repeat agreement;
- the answer-line rate per model;
- scores by kind and depth;
- list recall;
- the time per run.

## What follows

- **All pass:** v5 is proposed as the `long` role's version, replacing v3,
  and the 8-bit's v5 run a becomes the bar.
- **Any fails:** v5 stays a draft, v3 decides, and the failure is recorded
  with its cause.
