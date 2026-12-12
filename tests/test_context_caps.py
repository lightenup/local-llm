"""LiteLLM must not admit a prompt the profile behind it refuses.

gemma-4-26B-A4B's profiles stored 65,536 from 2026-10-20 to 2026-11-28 while
LiteLLM's `fast` admitted 131,072, the cap §41 decided. Every prompt in between
passed the proxy and came back HTTP 400 from oMLX. Nothing compared the two.
"""
import importlib
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "profiles"))
sys.path.insert(0, str(ROOT / "bench"))

import apply  # noqa: E402


def litellm_limits() -> list[tuple[str, str, int]]:
    """(model id, api_name, max_input_tokens) per LiteLLM entry on a profile.

    Benchmark entries (access group `bench`) are left out: no client uses
    them, and they set a limit above the window on purpose so that oMLX, not
    LiteLLM's OpenAI-tokenizer count, decides what fits (FINDINGS §75).
    """
    text = (ROOT / "proxy" / "litellm-config.yaml").read_text()
    out = []
    for entry in re.split(r"\n\s*- model_name:", text)[1:]:
        if re.search(r'access_groups:\s*\["bench"\]', entry):
            continue
        m = re.search(r"model:\s*openai/([^\s:]+):([\w-]+)", entry)
        n = re.search(r"max_input_tokens:\s*(\d+)", entry)
        if m and n:
            out.append((m.group(1), m.group(2), int(n.group(1))))
    return out


def profile_caps() -> dict[tuple[str, str], int]:
    """(model id, api_name) -> max_context_window, where a profile sets one."""
    caps = {}
    for module, model_id in apply.PROFILE_SETS.values():
        for p in importlib.import_module(module).PROFILES:
            cap = p["settings"].get("max_context_window")
            if cap:
                caps[(model_id, p["api_name"])] = cap
    return caps


class TestContextCaps(unittest.TestCase):
    def test_entries_found(self):
        self.assertGreater(len(litellm_limits()), 5)

    def test_litellm_never_admits_more_than_the_profile_serves(self):
        caps = profile_caps()
        for model_id, api_name, limit in litellm_limits():
            cap = caps.get((model_id, api_name))
            if cap is None:
                continue  # no profile cap: the base or the engine plan bounds it
            with self.subTest(route=f"{model_id}:{api_name}"):
                self.assertGreaterEqual(cap, limit)


if __name__ == "__main__":
    unittest.main()
