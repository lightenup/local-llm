"""Trial profiles for `Qwen4-35B-A3B-oQ4e-mtp`, measured for the `fast` role.

Backlog A18, 2026-12-05. Qwen4-35B-A3B is the released form of the qwen4_exp
architecture (Flash-Next previewed it): 35B total, about 3B active, an MTP
head and per-layer n-gram embeddings. Of the six builds ranked on the reason
suites against the mixed 8-bit, the oQ4e sat within 0.6 points and the plain
4-bit 2.4 below; the oQ6e sat nearest but evicts the 8-bit when it takes
gemma-4-26B's place, and the oQ4e does not (results/a18_*). Not wired to any
alias.

Mirrors qwen36.py profile for profile, so a difference against Qwen3.6 is the
model and not the policy, and the names (code/agent/reason/longctx) are the
ones engine_checks.py looks up; the served ids are `q4-*`. `fast` is decided
on agent and code, against gemma's g4m-agent and g4m-code.

Thinking defaults ON in this template, so every profile states
`enable_thinking` twice, as qwen36.py does. Sampling is the Qwen family's
published non-thinking values (the checkpoint's generation_config.json holds
the thinking ones: temperature 1.0, top_p 0.95, top_k 20). The build carries
its own MTP head, so penalties stay neutral: oMLX takes any request that needs
a logits processor off the MTP path (oq4e.py).

The checkpoint ships Qwen's tokenizer as Python; `trust_remote_code` is set on
the base model only, for code byte-identical to Qwen/Qwen4-35B-A3B at
849378c8db (backlog A18). Context: the native window is 1,048,576; every
profile caps at gemma's 131,072 except `q4-long`, verified to 262,144.

Since 2026-12-14 `q4-long` serves the `long` role (backlog A19, FINDINGS
§78), loaded on demand, so `trust_remote_code` stays on. The other three
profiles stay trials with no alias.
"""

from __future__ import annotations

VERIFIED_CONTEXT = 131072
LONG_CONTEXT = 262144
CHECKPOINT_CONTEXT = 1048576

PROFILES: list[dict] = [
    {
        "name": "code",
        "api_name": "q4-code",
        "display_name": "Qwen4 35B-A3B oQ4e — Code",
        "description": "Trial (backlog A18). Thinking off, Qwen non-thinking sampling.",
        "settings": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "force_sampling": True,
            "min_p": 0.0,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_context_window": VERIFIED_CONTEXT,
            "max_tokens": 32768,
        },
    },
    {
        "name": "agent",
        "api_name": "q4-agent",
        "display_name": "Qwen4 35B-A3B oQ4e — Agent",
        "description": "Trial (backlog A18) for `fast`. Low temperature for tool-call arguments, thinking off.",
        "settings": {
            "temperature": 0.3,
            "top_p": 0.8,
            "top_k": 20,
            "force_sampling": True,
            "min_p": 0.0,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_context_window": VERIFIED_CONTEXT,
            "max_tokens": 8192,
            "max_tool_result_tokens": 16384,
        },
    },
    {
        "name": "reason",
        "api_name": "q4-reason",
        "display_name": "Qwen4 35B-A3B oQ4e — Reason",
        "description": "Trial (backlog A18). Thinking on with the 27B's 8,192-token budget.",
        "settings": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "force_sampling": True,
            "min_p": 0.0,
            "enable_thinking": True,
            "preserve_thinking": True,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
            "thinking_budget_enabled": True,
            "thinking_budget_tokens": 8192,
            "max_context_window": VERIFIED_CONTEXT,
            "max_tokens": 32768,
        },
    },
    {
        "name": "longctx",
        "api_name": "q4-long",
        "display_name": "Qwen4 35B-A3B oQ4e — Long context",
        "description": "The `long` role since 2026-12-14 (FINDINGS §78), served on "
                       "demand. Thinking off at the card's non-thinking sampling.",
        "settings": {
            # The card's non-thinking set (profiles/cards.py) for long test v6;
            # presence_penalty 1.5 left out: the MTP path ignores it (§72).
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "force_sampling": True,
            "min_p": 0.0,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            # Long test v6 and retrieval verified it at 262k (§75, §78); `long`
            # admits 262,144, and the cap must cover it (test_context_caps).
            "max_context_window": LONG_CONTEXT,
            "max_tokens": 32768,
        },
    },
]

# oMLX disables MTP for any request that needs a logits processor (oq4e.py), so
# these must stay neutral or the speed being measured is not the MTP speed.
MTP_NEUTRAL = {
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}

ENGINE_LEVEL_FIELDS = (
    "mtp_enabled", "vlm_mtp_enabled", "vlm_mtp_draft_model",
    "vlm_mtp_draft_block_size", "dflash_enabled", "dflash_draft_model",
    "specprefill_enabled", "turboquant_kv_enabled",
    "qwen35_ane_prefill_enabled", "external_engine", "trust_remote_code",
)


def validate() -> list[str]:
    """Return a list of problems; empty means the set is internally consistent."""
    problems: list[str] = []
    names = [p["name"] for p in PROFILES]
    apis = [p["api_name"] for p in PROFILES]
    if len(set(names)) != len(names) or len(set(apis)) != len(apis):
        problems.append("duplicate profile name or api_name")
    for p in PROFILES:
        n, s = p["name"], p["settings"]
        if not s.get("force_sampling"):
            problems.append(f"{n}: force_sampling must be set or clients override it")
        if "enable_thinking" not in s:
            problems.append(f"{n}: enable_thinking must be explicit; the template defaults it on")
        ctk = s.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") != s.get("enable_thinking"):
            problems.append(f"{n}: chat_template_kwargs.enable_thinking must match enable_thinking")
        if s.get("enable_thinking") and s.get("temperature") == 0:
            problems.append(f"{n}: greedy decoding in thinking mode is discouraged")
        if s.get("thinking_budget_enabled") and not s.get("thinking_budget_tokens"):
            problems.append(f"{n}: thinking budget enabled with no token count")
        for field, neutral in MTP_NEUTRAL.items():
            if field in s and s[field] != neutral:
                problems.append(f"{n}: {field}={s[field]} would take requests off the MTP path")
        for field in ENGINE_LEVEL_FIELDS:
            if field in s:
                problems.append(f"{n}: {field} is engine-level; on a profile it forces a reload")
        cap = LONG_CONTEXT if n == "longctx" else VERIFIED_CONTEXT
        if (s.get("max_context_window") or 0) > cap:
            problems.append(
                f"{n}: max_context_window {s['max_context_window']} is above the "
                f"verified cap {cap}"
            )
    return problems


if __name__ == "__main__":
    probs = validate()
    for p in PROFILES:
        print(f"{p['api_name']:<11} {p['display_name']}")
    print()
    if probs:
        print("PROBLEMS:")
        for p in probs:
            print(f"  - {p}")
        raise SystemExit(1)
    print("validation: OK")
