# The doctor: `bench/doctor.py`

A layered self-check that the local LLM stack is doing what it is configured
to do. It exists because this stack's dominant failure mode is **configured
and inert**: something enabled, no error, and no effect (FINDINGS §24). Every
instance so far was found by measuring, not by reading config.

## Status: scheduled `--quick`, full run by hand (since 2026-11-10)

Until 2026-11-10 the doctor ran only when someone ran it. A failing check
stayed invisible until the next run, which happened twice in October 2026:
the engine layer would have flagged the `reason` profile's engine fields
(§38), and the 8-bit decode floor had been failing for weeks while measuring
the wrong decode path (§39).

Since FINDINGS §43:

- The LaunchAgent `$LAUNCHD_PREFIX.doctor-quick`
  (`proxy/launchd/doctor-quick.plist.template`) runs
  `doctor.py --quick --out $LLM_LOG_DIR/doctor.json` every 6 hours. It has no
  `RunAtLoad`: after a login the stack supervisor kicks it once, 5 minutes
  after LiteLLM and oMLX first both answer.
- `llm_queue`'s `/metrics` on `:9464` exports the result as
  `local_doctor_success` (0 or 1) and `local_doctor_last_run_timestamp_seconds`.
  The homelab Prometheus scrapes it and alerts when it fails or goes stale.
- The scheduled run writes to the log directory, not `results/doctor.json`,
  so the tracked record changes only when someone runs the doctor by hand.
- `--quick` still sends one short chat request per role alias, through
  LiteLLM and the queue. The full run uses the GPU for timed probes, so it
  stays manual.

**Run the full doctor by hand:**

- after any change to oMLX, LiteLLM, the profiles, the queue or the power setup;
- after an oMLX or LiteLLM upgrade;
- before a long or unattended job (overnight runs, benches);
- when something "feels off" (slow, looping, refusals).

Run now through the agent: `launchctl kickstart gui/$(id -u)/$LAUNCHD_PREFIX.doctor-quick`.

## Running it

```bash
python3 bench/doctor.py                 # all layers, ~1-2 min, uses the GPU
python3 bench/doctor.py --quick         # config + cheap probes only, seconds
python3 bench/doctor.py --layer engine  # one layer (repeatable: --layer a --layer b)
python3 bench/doctor.py --quick --out /tmp/doctor.json   # write the JSON elsewhere
```

- Exit code 0 means all checks passed, 1 means at least one failed.
- Each line is tagged `obs` (observed behaviour) or `cfg` (read
  configuration). They are not equal evidence: `cfg` passing means the
  setting is there, not that it works.
- Every run overwrites `results/doctor.json` (`{at, results[]}`). It is not a
  history. Fault-injection runs overwrite it too, so re-run after one.
- `--quick` skips anything that generates on the GPU: decode floors and
  sampling checks.
- A check that cannot run in the current state prints `SKIP` and counts as a
  pass. Today only one does: "8-bit served by the shipped engine" skips while
  Flash-Next is resident and the 8-bit is not, because the two do not fit
  together and oMLX refuses the load with a 507 rather than evicting.

## Layers and checks

Layers run in this order: the cheapest and most fundamental first.

| layer | what it guards | checks |
|---|---|---|
| **host** | the Mac under everything (§37) | sleep prevented during inference (`inference_awake` running, or AC sleep 0), AC wake-on-network off, on AC power, lid open, no thermal-emergency sleep in 24 h |
| **engine** | oMLX | server responds; profiles match `profiles/definitions.py` (and carry no engine fields); 8-bit base engine variant, base context included, equals `SHIPPED_VARIANT` (`splash_262k`, §48); the 8-bit is served by that engine with the context it needs (Splash serving, planned context ≥ 262,144, §44/§45); no retired profiles served; *full only:* each profile in `SAMPLING_PROFILES` actually samples (4 identical requests, at least 2 distinct, §39); oQ4e speculative decode above its floor (§23) |
| **queue** | `proxy/llm_queue.py` (§38) | queue reachable; the LiteLLM container's `OMLX_BASE_URL` matches the compose file (reports LIVE, or BYPASSED after a rollback); *full only:* a LiteLLM request is granted by the queue |
| **proxy** | LiteLLM, the contract every client uses | reachable; each role alias answers; access group refuses out-of-group models; `enable_pre_call_checks` on (§16); router fallbacks empty (C2) |
| **harness** | opencode | provider env vars visible to non-interactive shells (§24); every agent's model is declared; Spec Kit commands are stock |

Knobs at the top of the file: `MTP_FLOORS`, `SHIPPED_VARIANT`,
`SAMPLING_PROFILES`, `ROLE_ALIASES`, and the env vars `PROXY_BASE` (default
`:4000`) and `LLM_QUEUE_BASE` (default `:8001`).

## Reading a failure

| failing check | usual meaning | where to look |
|---|---|---|
| sleep prevented during inference | `$LAUNCHD_PREFIX.inference-awake` not running | `launchctl print gui/$(id -u)/$LAUNCHD_PREFIX.inference-awake`, FINDINGS §37 |
| no thermal-emergency sleep in 24 h | the Mac hit a thermal emergency | `pmset -g log \| rg Thermal`, §37 |
| profiles match their definitions | profile drift, or engine fields copied into a profile | `python3 profiles/apply.py` re-applies, §38 |
| 8-bit base engine variant | base drifted from `set_variant.py` | `python3 bench/set_variant.py apply splash_262k`, §38/§48 |
| 8-bit served by the shipped engine | Splash not running the model, or it planned less context than `qwen-long` needs | `set_variant.py apply splash_262k` reloads and checks; Splash's log (path in oMLX's `external_engines.splash` status), §44/§45 |
| profile samples: … (1/4 distinct) | a decode path ignores the sampler, so agents will loop | §39 |
| speculative decode active | the drafter loaded but is not accelerating | §23 |
| LiteLLM upstream matches compose | compose edited without recreating the container | `cd proxy && docker compose up -d` |
| role alias answers | LiteLLM or oMLX down, or a key or alias problem | `docker logs litellm`, `~/.omlx/logs/server.log` |

## Adding a check

1. Pick the layer and add `d.check(layer, name, kind, fn)`, where `fn()`
   returns `(ok, detail)`. A check that raises counts as a fail.
2. Prefer `kind="behaviour"`: observe the effect, not the setting. Use
   `"config"` only when the effect cannot be observed cheaply, and say so.
3. Put anything that generates on the GPU after the `if d.quick: return` of
   its layer.
4. **Fault-inject before trusting it.** Make the condition false and confirm
   the check fails. The doctor has caught itself being inert this way
   (the harness env-var check, §24). Best of all, run it against the real
   failure before fixing it, as the sampling check was (§39).
5. Reference the FINDINGS section the check comes from in a comment.

## Related

- `profiles/apply.py --verify-only`: the profile-definition check, which
  `engine` calls.
- homelab-proxmox `scripts/healthcheck/llm-router-doctor.py`: the homelab
  gateway's own doctor. It is separate and does not call this one.
