# Short names

Every FINDINGS section, backlog item and open method weakness has an ID (§59,
A18, Open 2) and a short name. The ID is for lookup; the name is for reading.
Prose written for a person (replies, summaries, PR descriptions) uses the name
and adds the ID in brackets only where the reader may want to look it up:
"the DaisyRose round (§59)", then "the DaisyRose round". Files keep their IDs
in headings and cross-references.

`tests/test_names.py` fails when a FINDINGS section or backlog item has no
entry here, so a new heading needs a name the day it is written.

## FINDINGS sections

| ID | short name |
|---|---|
| §1 | untuned starting state |
| §2 | accelerators-off baseline |
| §3 | ANE prefill rejected |
| §4 | MTP decode win |
| §5 | 262k context ceiling |
| §6 | profile architecture |
| §7 | opencode wiring |
| §8 | first validation runs |
| §9 | cache and scheduler levers |
| §10 | early open questions |
| §11 | leaderboard upload privacy |
| §12 | Coder-Next re-baseline |
| §13 | Coder-Next loses on quality |
| §14 | variability check |
| §15 | best-of-N looked useful |
| §16 | routing layer limits |
| §17 | best-of-N fails |
| §18 | prefill memory guard |
| §19 | 8-bit and oQ4e lineup |
| §20 | prefix-cache hit rate |
| §21 | task-shaped metrics mislead |
| §22 | GGUF big-MoE probe |
| §23 | DFlash2 no-op in oMLX |
| §24 | first full agent session |
| §25 | Spec Kit A/B |
| §26 | Flash-Next first look |
| §27 | Flash-Next residency closure |
| §28 | leaderboard as prior art |
| §29 | OptiQ and gemma reason arms |
| §30 | gemma-31B wins, slower |
| §31 | taskbench saturates |
| §32 | gemma-31B 65k ceiling |
| §33 | wiring `plan` |
| §34 | 35B-A3B class cannot code |
| §35 | stale guard refusal |
| §36 | pinning, not memory |
| §37 | thermal sleeps |
| §38 | llm_queue ordering proxy |
| §39 | greedy agent loops |
| §40 | gemma round, part 1 |
| §41 | gemma takes `fast` |
| §42 | Flint round |
| §43 | stack supervision |
| §44 | Splash speed |
| §45 | Splash accuracy and coexistence |
| §46 | Qwen3.6 first look |
| §47 | Qwen3.6 in the 8-bit's roles |
| §48 | Splash ships |
| §49 | Inkling first look |
| §50 | Inkling on newer engines |
| §51 | Splash 1.7.3 speed sweep |
| §52 | Splash 1.7.3 round |
| §53 | batch-decode correction |
| §54 | `fast` audit |
| §55 | vllm-metal cross-check |
| §56 | 6-bit oQ6 ties the 8-bit |
| §57 | KL ranks builds |
| §58 | wired-limit raise |
| §59 | DaisyRose round |
| §60 | llm_queue 11-hour stall |
| §61 | roles under the decision rule |
| §62 | Flash-Next on mlx-serve |
| §63 | Splash 1.7.6 under the 8-bit |
| §64 | Qwen4 trial |
| §65 | open tests after the Qwen4 trial |
| §66 | Qwen4 under the new method |
| §67 | the long test's own faults |
| §68 | long test v4 validation |
| §69 | long test v4.1 validation |
| §70 | the 8-bit's forced sampling |
| §71 | Flash-Next at 262k |
| §72 | cards against profiles |
| §73 | gemma `coder` at card settings |
| §74 | incumbent bars at card settings |
| §75 | long test v6 validation |
| §76 | vendor settings adopted |
| §77 | `long` a quality role |
| §78 | Qwen4 takes `long` |

## Backlog items

| ID | short name |
|---|---|
| A1 | Coder-Next 6-bit |
| A2a | oQ build method |
| A2b | quantisation comparison |
| A2c | oQ4e becomes `fast` |
| A3 | small routing model |
| A3b | memory guard |
| A4 | DeepSeek V4-Flash ceiling test |
| A5 | MoE expert streaming |
| A6 | Flash-Next trial |
| A6b | QSA above 131k |
| A6c | on-demand model swapping |
| A7 | OptiQ and gemma-31B candidates |
| A7b | OptiQ MTP side-car |
| A7c | OptiQ and gemma reason arms |
| A8 | `plan` on gemma-31B |
| A9 | 35B-A3B candidates |
| A10 | gemma round |
| A11 | general and safety suites |
| A12 | Qwen3.6 trial |
| A13 | Inkling trial |
| A14 | oQ4e on Splash |
| A15 | 6-bit 27B build |
| A16 | DaisyRose trial |
| A17 | `coder` rematch |
| A18 | Qwen4 trial |
| A19 | Qwen4 for `long` |
| B1 | prefix cache in real sessions |
| B2 | long context above 136k |
| B3 | sampling variance floor |
| B4 | DFlash |
| B5 | Ollama/GGUF lane |
| B6 | second engine |
| B7 | live-stack interference |
| B8 | Splash 1.8 upgrade |
| C1 | LiteLLM with Postgres |
| C2 | local/cloud alias |
| C3 | role aliases |
| C4 | tool calls through the proxy |
| C5 | proxy latency |
| C6 | harness behind the proxy |
| C7 | Mac setup gotchas |
| C8 | Hermes over the tailnet |
| C9 | best-of-N in the proxy |
| C10 | `long` window refusal |
| D1 | task-shaped profile benchmarks |
| D2 | best-of-N re-costing |
| D3 | candidate gate |
| D4 | report honours short generations |
| D5 | mathqa budget fault |
| D6 | episode-shaped agent evaluation |
| D7 | model scout |
| D9 | KL first step |
| D10 | decision rule |
| D11 | vendor settings decide |
| D12 | the 8-bit's run-order drift |
| E1 | diagram corpus spike |
| E2 | diagram SFT |
| E3 | diagram GRPO |
| E4 | serving the tuned model |
| F1 | vision |
| F2 | local document parsing |

Backlog parts cited as § letters: §G is "open questions", §H is "settled, do
not re-open".

## Open method weaknesses (`docs/METHOD.md`, Open)

| ID | short name |
|---|---|
| Open 1 | reasoner tested thinking off |
| Open 2 | long test at its ceiling |
| Open 3 | taskbench saturated |
| Open 4 | KL uncalibrated |
| Open 5 | KL across checkpoints |
| Open 6 | no embed/rerank benchmark |
| Open 7 | tool-schema suite saturates |
| Open 8 | brittle flip tie-break |
| Open 9 | contracts don't block `coder` |
| Open 10 | normal-approximation interval |
