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

*Run 2026-12-06 13:31–23:18 (`bench/a18_reason_more.sh`): Qwen4 13:31–16:30,
the 8-bit 16:30–23:18. Pooled by `bench/pool_paired.py`
(`results/paired_card_reason_pooled.json`).*

| measure | incumbent (8-bit) | candidate (Qwen4) | difference, 95% interval | reading |
|---|---|---|---|---|
| this run, mmlu_pro 1,500 | 83.3 | 84.0 | | |
| primary, pooled: mmlu_pro 1,900 + gsm8k 500 = 2,400 paired | 83.8 / 97.4 | 83.9 / 96.8 | −0.08 [−1.31, +1.14]; 113 discordant to the 8-bit, 111 to Qwen4 | **equivalent** within ±2 |
| capped answers | 44 of 1,900 | 22 of 1,900 | | under the 1% warning |
| run time, this run | 24,434 s | 10,667 s | 2.3x faster | |

Equivalent, so the tie-breaks decide (`docs/METHOD.md`, Deciding), first
difference wins:

1. Deterministic taskbench flips: no taskbench was run for `reasoner`; no
   evidence.
2. KL against bf16: between builds of one checkpoint only; does not apply.
3. Resident memory, oMLX's own accounting: Qwen4 33.0 GB loaded, the 8-bit
   39.8 GB (its Splash KV pool is sized for `long`'s 262k). Qwen4 is smaller.
4. Speed: Qwen4 2.3–2.7x faster through the suites.

The tie-breaks favour the candidate. Adoption also needs every role's gate
"with the lineup it would join", and that was not run for this role: the
Qwen4 gate (§64) ran in gemma's place. As `reasoner` Qwen4 joins beside the
8-bit (still `coder` and `long`), gemma (`fast`) and the embed/rerank pair:
39.8 + 21.5 + 33.0 + 1.3 = 95.6 GB, above oMLX's 80.9 GB soft target and
its ~90 GB ceiling, and the plain 4-bit loaded beside the lineup on
2026-12-05 evicted gemma and the embed/rerank pair (§64). The secondary
check, the same suites thinking off, reads −2.0 [−4.7, +0.7], no collapse.

**Verdict:** equivalent, ahead on the tie-breaks, and not shown to fit beside
the lineup it would join, so the 8-bit keeps `reasoner` until a gate in that
configuration passes. FINDINGS: Qwen4 under the new method (§66).

### The gate in the reasoner configuration, 2026-12-07

`bench/candidate_gate.py` with the shipped lineup loaded (the 8-bit, gemma,
embed/rerank; `results/a18_gate_reasoner_beside.json`): loading Qwen4
evicted gemma and the embed/rerank pair (pool 63.4 to 74.2 GiB), so the gate
rejects it: "cannot serve while the lineup is resident". The lineup was
restored with no drift.

**Final verdict:** equivalent and ahead on the tie-breaks, and it fails the
gate with the lineup it would join, so the 8-bit keeps `reasoner`. The trial
closes.
