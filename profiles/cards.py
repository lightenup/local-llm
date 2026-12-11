#!/usr/bin/env python3
"""The vendors' recommended sampling, per model and mode (backlog D11).

Primary comparisons run each arm at its model card's sampling for the role's
mode, and the served profiles carry the same values. This file is the record
of what the cards say, so a profile can be checked against it.

Source rule (D11): the original vendor's model card text, per mode; else the
original repo's generation_config.json; else the quant's. Quant repos carry
no card: the 8-bit's README is a 24-line stub, and its generation_config.json
(1.0/0.95/20) is the thinking set only. Each entry names its source and the
date it was read; re-read a card when the vendor updates it.

    python3 profiles/cards.py            # deviations of every live profile set
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
          "repetition_penalty")

# Unset in a profile means oMLX's neutral value, not "whatever the card says".
NEUTRAL = {"min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}

_QWEN38 = {
    # Both Qwen3.8 cards give the same two sets, under "Quickstart > API Usage"
    # and again under "Best Practices > Sampling Parameters".
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "non_thinking": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                     "presence_penalty": 1.5, "repetition_penalty": 1.0},
}

CARDS: dict[str, dict] = {
    "Qwen/Qwen3.8-27B": {
        "source": "https://huggingface.co/Qwen/Qwen3.8-27B",
        "read": "2026-12-11",
        "thinks_by_default": True,
        "modes": _QWEN38,
    },
    "Qwen/Qwen3.8-Flash-Next": {
        "source": "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
        "read": "2026-12-11",
        "thinks_by_default": True,
        "modes": _QWEN38,
    },
    "Qwen/Qwen4-35B-A3B": {
        # The card's text read from Qwen's own FP8 repo, downloaded for the
        # Qwen4 trial: the same two sets as Qwen3.8, under "Quickstart" and
        # "Best Practices". generation_config.json holds the thinking set.
        # A v6 long-test arm (docs/validation/longctx_hard_v6.md), no role.
        "source": "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8",
        "read": "2026-12-11",
        "thinks_by_default": True,
        "modes": _QWEN38,
    },
    "google/gemma-4-26B-A4B-it": {
        # "Best Practices > Sampling Parameters": "Use the following
        # standardized sampling configuration across all use cases". No
        # penalties, no min_p, the same for thinking on and off.
        "source": "https://huggingface.co/google/gemma-4-26B-A4B-it",
        "read": "2026-12-11",
        "thinks_by_default": False,
        "modes": {m: {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0,
                      "presence_penalty": 0.0, "repetition_penalty": 1.0}
                  for m in ("thinking", "non_thinking")},
    },
}

# Local model id -> the upstream repo whose card applies.
UPSTREAM = {
    "Qwen3.8-27B-8bit": "Qwen/Qwen3.8-27B",
    "Qwen3.8-27B-oQ4e-mtp": "Qwen/Qwen3.8-27B",
    "Qwen3.8-Flash-Next-oQ4e-mtp": "Qwen/Qwen3.8-Flash-Next",
    "gemma-4-26B-A4B-it-oQ6e-mtp": "google/gemma-4-26B-A4B-it",
    "Qwen4-35B-A3B-oQ4e-mtp": "Qwen/Qwen4-35B-A3B",
}

# Card fields an engine cannot apply, so the profile carries the neutral value
# and the deviation is expected. oMLX's MTP path ignores presence_penalty, set
# per request or in a profile (FINDINGS §72); Splash applies it.
NOT_APPLICABLE = {
    "Qwen3.8-27B-oQ4e-mtp": {"presence_penalty": "oMLX's MTP path ignores it (§72)"},
    "Qwen3.8-Flash-Next-oQ4e-mtp": {"presence_penalty": "oMLX's MTP path ignores it (§72)"},
    "Qwen4-35B-A3B-oQ4e-mtp": {"presence_penalty": "oMLX's MTP path ignores it (§72)"},
}

# Profile sets that serve something (profiles/apply.py names): the lineup's
# roles, plus Flash-Next, roleless but picked by hand.
LIVE_SETS = ("qwen27b", "oq4e", "gemma4moe", "flashnext")


def mode_of(settings: dict, card: dict) -> str:
    thinking = settings.get("enable_thinking")
    if thinking is None:
        thinking = card["thinks_by_default"]
    return "thinking" if thinking else "non_thinking"


def deviations(model_id: str, settings: dict) -> dict[str, tuple]:
    """{field: (card, profile)} where a profile's sampling differs from its card."""
    card = CARDS[UPSTREAM[model_id]]
    want = dict(card["modes"][mode_of(settings, card)])
    for f in NOT_APPLICABLE.get(model_id, {}):
        want[f] = NEUTRAL[f]
    out = {}
    for f in FIELDS:
        have = settings.get(f)
        if have is None:
            have = NEUTRAL.get(f)
        if have is None or abs(float(have) - float(want[f])) > 1e-9:
            out[f] = (want[f], settings.get(f))
    return out


def live_profiles():
    """(set, model id, profile) for every profile in LIVE_SETS."""
    from apply import PROFILE_SETS
    for set_name in LIVE_SETS:
        module_name, model_id = PROFILE_SETS[set_name]
        for p in importlib.import_module(module_name).PROFILES:
            yield set_name, model_id, p


def main() -> int:
    n = 0
    for set_name, model_id, p in live_profiles():
        card = CARDS[UPSTREAM[model_id]]
        d = deviations(model_id, p["settings"])
        mode = mode_of(p["settings"], card)
        if d:
            n += 1
            diff = ", ".join(f"{f} {have} (card {want})" for f, (want, have) in d.items())
            print(f"  {p['api_name']:<12} {mode:<12} {diff}")
        else:
            print(f"  {p['api_name']:<12} {mode:<12} matches its card")
    print(f"\n{n} profile(s) deviate from their card")
    return 1 if n else 0


if __name__ == "__main__":
    raise SystemExit(main())
