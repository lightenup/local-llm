# Challenge card: <candidate> for `<role>`

*Written YYYY-MM-DD, before the first deciding run. Backlog item: <short name>
(<ID>). Nothing above "Result" changes once a deciding run has started; a
change starts a new card.*

## What is compared

| | |
|---|---|
| role | `<role>`, spec in `docs/METHOD.md` "Role specs" |
| incumbent | <model>, profile `<profile>`, engine <engine and version> |
| candidate | <model and build>, profile `<profile>`, engine <engine and version> |
| verdict type | quality / speed (non-inferiority), from the role spec |
| primary comparison | <suites or tasks, sample size, thinking on or off, as the role spec says> |
| benchmark versions | <id vN for each benchmark the card runs, from `bench/versions.py`> |
| margin | δ = 2 points (or the role spec's value) |
| speed threshold | <from the role spec, or "tie-break only"> |
| secondary checks | <from the role spec, plus any this card adds> |

## What the run can detect

Expected discordance <x%> (from <source>), <n> paired questions: the 95%
interval's half-width is about <±y> points. <If ±y is wider than δ, say so:
an inconclusive result is then the likely outcome, and the card says whether
that is worth the run.>

## Order and conditions

- Order: <A B | B A, interleaved where possible>, one session.
- Lineup during the run: <what stays loaded>.
- Outside traffic: <homelab gateway stopped / probes expected>.
- Substitutes for checks that cannot run: <none, or which and why>.

## Result

*Filled in after the run.*

| measure | incumbent | candidate | difference, 95% interval | reading |
|---|---|---|---|---|
| primary | | | | |
| speed | | | | |
| secondary | | | | |

**Verdict:** <better / equivalent / non-inferior / worse / inconclusive>, so
<adopt / keep the incumbent>. FINDINGS: <short name> (<§N>).
