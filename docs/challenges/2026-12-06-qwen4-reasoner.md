# Challenge card: Qwen4-35B-A3B-oQ4e for `reasoner`

*Written 2026-12-06, before the first deciding run. Backlog item: Qwen4 trial
(A18). Screen: the open tests (§65) put it level with the 8-bit on the
questions both finished, so within 5 points.*

## What is compared

| | |
|---|---|
| role | `reasoner`, spec in `docs/METHOD.md` "Role specs" |
| incumbent | Qwen3.8-27B-8bit, bare id with thinking on, Splash 1.7.6, oMLX 0.8.5 |
| candidate | Qwen4-35B-A3B-oQ4e-mtp, bare id with thinking on, oMLX 0.8.5 MLX path with MTP |
| verdict type | quality |
| primary comparison | mmlu_pro and gsm8k at 500, thinking on, deterministic sampling, answer budget 32,768 (`accuracy.py --thinking --max-tokens 32768`), pooled |
| margin | δ = 2 points |
| speed threshold | tie-break only |
| secondary checks | capped answers per arm (`paired_compare.py` warns past 1%); the same suites thinking off (§64's mixed 8-bit reference run is not the incumbent, so this reads §65's 8-bit thinking-off arm for screening only) |

## What the run can detect

Discordance between the two models with thinking on was 7.3% (§65, 73 of
1,000). At 1,000 paired questions the 95% interval's half-width is about
±1.7 points, inside δ, so equivalence or a difference beyond 2 points is
reachable.

## Order and conditions

- Order: the 8-bit, then the candidate, one session (the suites cannot be
  interleaved per question).
- Lineup during the run: the 8-bit and the embed/rerank pair stay loaded;
  gemma is unloaded while the candidate runs.
- Outside traffic: homelab gateway stopped.
- Substitutes: none. The harness cannot apply the served 8,192-token
  thinking budget (METHOD Open 1); the 32,768 answer budget stands in, as
  the role spec says.

## Result

*Run 2026-12-06 09:21–12:37 (`bench/a18_cards.sh`), Splash 1.7.6 and oMLX
0.8.5. The 32,768 answer budget applied: both result files record
`max_tokens` 32768.*

| measure | incumbent (8-bit) | candidate (Qwen4) | difference, 95% interval | reading |
|---|---|---|---|---|
| primary: mmlu_pro / gsm8k, 1,000 paired | 85.0 / 97.4 | 84.0 / 96.8 | −0.80 [−2.44, +0.84] | inconclusive: the lower end is past −2 |
| capped answers | 9 / 0 | 6 / 0 | | level, no warning |
| run time (tie-break only) | 7,289 s / 1,104 s | 2,741 s / 533 s | 2.7x / 2.1x faster | |

With the cap at 32,768 the 8-bit's mmlu_pro is 85.0, against 80.8 at the old
8,192 cap (§65): the old cap was costing it about four points.

**Verdict:** inconclusive, so the 8-bit keeps `reasoner`. The rule allows more
questions: mmlu_pro has 12,032, and about 2,000 more paired questions would
bring the interval inside ±2 if the difference stays near −0.8. FINDINGS: Qwen4 under the new method (§66).

## Addendum: more questions, written before the second run

*Written 2026-12-06 13:15, after the inconclusive result above and before any
further run. The rule allows more questions when the suite has them
(`docs/METHOD.md`, Deciding).*

- **Run:** mmlu_pro at 1,500, thinking on, deterministic, answer budget
  32,768, both models. oMLX samples with a fixed seed, but a larger sample is
  not a superset of a smaller one, so most of these are new questions.
- **Order:** the candidate first, then the incumbent (the first run went
  incumbent first), so drift falls on both arms.
- **Primary comparison, final:** all paired questions from both runs, mmlu_pro
  pooled by question id (a question in both samples counts once, from the
  first run) plus the first run's gsm8k. About 2,400 paired questions; at the
  first run's 7% discordance the interval's half-width is about ±1.1 points.
- **Verdict** by the same rule and margin: better, worse, equivalent within
  ±2, or inconclusive. If still inconclusive, the incumbent keeps the role and
  the trial closes; no third run.

### Result of the addendum

*Filled in after the run.*

**Verdict:** more questions running since 13:20 (Qwen4, then the 8-bit);
the pooled verdict is due about 21:50.
