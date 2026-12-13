# Challenge card: gemma-4-26B-A4B-it-oQ6e for `coder`

*Written 2026-12-11, before the first deciding run. Backlog item: gemma for
`coder` (A17). Screen: the stored greedy arms put the MoE +6.0 points ahead
on the code suites (§61; 8-bit 2026-12-01, MoE 2026-12-06, different
sessions). gemma-31B was the other candidate; it failed the gate the same day,
evicting the reranker beside the lineup (`results/a17_gate_g4_31b.json`).
Nothing above "Result" changes once a deciding run has started; a change
starts a new card.*

## What is compared

| | |
|---|---|
| role | `coder`, spec in `docs/METHOD.md` "Role specs" |
| incumbent | Qwen3.8-27B-8bit, profile `qwen-code` (0.7 / 0.80 / 20, `presence_penalty` 1.5, thinking off), Splash 1.7.6, oMLX 0.8.5 |
| candidate | gemma-4-26B-A4B-it-oQ6e-mtp, profile `g4m-code` (1.0 / 0.95 / 64, thinking off), oMLX 0.8.5 MLX path with MTP |
| verdict type | quality |
| primary comparison | humaneval (164), mbpp (500), livecodebench (500), thinking off, pooled: 1,164 paired questions. Each arm through its LiteLLM benchmark entry at its card's sampling (`accuracy.py code --litellm bench-qwen-code` / `bench-g4m-code`), backlog D11 |
| benchmark versions | accuracy v2 (draft, D11), taskbench v1, toolschema v1 |
| margin | δ = 2 points |
| speed threshold | tie-break only |
| secondary checks | taskbench (all tasks) through each arm's code profile, 5 repeats; the tool-schema suite, 5 repeats. A task the incumbent passes on every attempt and the candidate fails on every attempt blocks, whatever the p-value (METHOD Open 9, settled 2026-12-11) |

**Draft version.** accuracy v2 is the D11 draft. The verdict is read now and
stands provisionally; it is final when D11's step 6 adopts v2. Both arms run
v2, so the pairing is valid.

## What the run can detect

Discordance between the two stored greedy arms was 12.2% (142 of 1,164).
Sampling at the cards' values adds repeat noise on top, so expect 13–16%. At
1,164 paired questions the 95% interval's half-width is then about ±2.0–2.3
points: a difference like the screen's +6 is clearly resolved; equivalence
within ±2 is borderline.

## Order and conditions

- Order: code suites the 8-bit, then the MoE (the runner cannot interleave
  per question); taskbench and tool-schema the MoE, then the 8-bit (A B B A
  across the session). One session.
- Lineup during the run: the 8-bit, the MoE and the embed/rerank pair stay
  loaded; nothing is unloaded between arms.
- Outside traffic: the homelab gateway is **not** stopped. Its probes reach
  the lineup's models through llm_queue every ~5 minutes; METHOD notes they do
  not affect accuracy, and this card has no timing measure. The code suites
  skip the queue (benchmark entries); taskbench and tool-schema go through it
  (`PROXY_BASE=:8001`).
- Substitutes: none.

## Result

*Filled in 2026-12-11 after the run (13:39–17:07, `results/a17_coder.log`).*

| measure | incumbent | candidate | difference, 95% interval | reading |
|---|---|---|---|---|
| primary | 956 / 1,164 (82.1%) | 1,039 / 1,164 (89.3%) | +7.13 [+5.13, +9.13], 32 flips to the 8-bit, 115 to the MoE, p < 0.00001 | better: the interval is above +2 |
| speed | code suites 76 min | code suites 112 min | | tie-break only, not read |
| secondary | taskbench 42/42 capable, 209/220 attempts; tool-schema 295/300 | taskbench 39/42, 195/220; tool-schema 300/300 | taskbench per attempt −3.33 [−6.67, 0.00]; tool-schema +1.67 [+0.22, +3.12] | **contract failure:** `py-diff` 5/5 against 0/5 |

Per suite (`results/paired_a17_code.json`): humaneval 92.7 → 93.9 (p 0.79),
mbpp 78.4 → 85.0, livecodebench 82.4 → 92.0 (both p < 0.0001, Holm). The MoE
capped 29 answers against the 8-bit's 7; capped answers score wrong, so the
cap works against the candidate.

The contract failure: `py-diff` asks for `chunk(xs, n)` "splitting a list
into lists of at most n items" and asserts `chunk([1,2,3,4,5],2) ==
[[1,2],[3,4],[5]]`. The MoE wrote a generator (`yield xs[i:i + n]`) on all
five attempts, which fails the equality; the 8-bit returned a list each time.
Reproduced after the run through llm_queue with `g4m-code`. The other way,
the 8-bit failed `math-timeout` in the tool-schema suite 0/5 against 5/5;
the rule blocks candidates only, so that one is recorded, not acted on.
Doctor after the restore: one transient `proxy reachable` 404 during the
restore, 25/25 on a rerun.

**Verdict:** blocked. The MoE is better on the primary comparison (+7.13
[+5.13, +9.13]) and fails a task the 8-bit passes every time, which blocks a
`coder` candidate whatever the p-value (METHOD Open 9). The 8-bit keeps
`coder`. Final 2026-12-12: D11 step 6 adopted accuracy v2, and the owner kept
`py-diff` as written (§76).
