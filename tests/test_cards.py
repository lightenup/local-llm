"""profiles/cards.py: every live profile set has a card, and deviations are
read per mode with unset fields at oMLX's neutral value (backlog D11).

Run: python3 -m unittest tests.test_cards
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "profiles"))
import cards  # noqa: E402


class CardsTest(unittest.TestCase):
    def test_every_live_profile_has_a_card_with_both_modes(self):
        seen = 0
        for _, model_id, p in cards.live_profiles():
            card = cards.CARDS[cards.UPSTREAM[model_id]]
            self.assertTrue(card["source"].startswith("https://"), model_id)
            for mode in ("thinking", "non_thinking"):
                self.assertEqual(set(card["modes"][mode]), set(cards.FIELDS), model_id)
            seen += 1
        self.assertGreater(seen, 0)

    def test_matching_profile_has_no_deviations(self):
        s = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "enable_thinking": True}
        self.assertEqual(cards.deviations("Qwen3.8-27B-8bit", s), {})

    def test_mode_follows_the_template_default_when_unset(self):
        s = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
        # Qwen thinks by default, so an unset flag is read against thinking.
        self.assertIn("temperature", cards.deviations("Qwen3.8-27B-8bit", s))
        s["enable_thinking"] = False
        self.assertEqual(cards.deviations("Qwen3.8-27B-8bit", s), {})

    def test_unset_penalty_is_neutral_not_the_card(self):
        s = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "enable_thinking": False}
        self.assertEqual(cards.deviations("Qwen3.8-27B-8bit", s),
                         {"presence_penalty": (1.5, None)})

    def test_unset_core_field_is_a_deviation(self):
        s = {"top_p": 0.95, "top_k": 64}
        self.assertIn("temperature", cards.deviations("gemma-4-26B-A4B-it-oQ6e-mtp", s))

    def test_penalty_not_applicable_on_omlx_mtp_path(self):
        s = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "enable_thinking": False}
        self.assertEqual(cards.deviations("Qwen3.8-27B-oQ4e-mtp", s), {})
        s["presence_penalty"] = 1.5      # inert there, so flagged
        self.assertIn("presence_penalty", cards.deviations("Qwen3.8-27B-oQ4e-mtp", s))

    def test_live_profiles_match_their_cards(self):
        for set_name, model_id, p in cards.live_profiles():
            self.assertEqual(cards.deviations(model_id, p["settings"]), {},
                             p["api_name"])


if __name__ == "__main__":
    unittest.main()
