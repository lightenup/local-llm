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

*Filled in after the run.*

| measure | incumbent | candidate | difference, 95% interval | reading |
|---|---|---|---|---|
| primary | | | | |
| speed | | | | |
| secondary | | | | |

**Verdict:** running (`bench/a17_coder.sh`, started 2026-12-11).
