"""Tests for bench/longctx_hard.py's facts, questions, haystack and scoring.

Run: python3 -m unittest discover -s tests -v
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import longctx_hard as lh  # noqa: E402


class Facts(unittest.TestCase):
    def setUp(self):
        self.facts = lh.make_facts(random.Random(1))

    def test_shape(self):
        ships = self.facts["shipments"]
        self.assertEqual(len(ships), len(lh.CATEGORIES) * lh.PER_CATEGORY)
        self.assertEqual(len({s["id"] for s in ships}), len(ships))
        self.assertTrue(all(a != b for a, b in self.facts["forward"].items()))

    def test_questions_answer_from_the_facts(self):
        qs = lh.build_questions(self.facts, random.Random(2))
        self.assertEqual(len(qs), 10)
        corr = self.facts["correction"]
        last = [q for q in qs if q["kind"] == "correction"][1]
        self.assertEqual(last["expected"], str(corr["new"]))
        for q in qs:
            if q["kind"] == "count":
                self.assertEqual(q["expected"], str(lh.PER_CATEGORY))

    def test_same_seed_same_questions(self):
        a = lh.build_questions(lh.make_facts(random.Random(7)), random.Random(7))
        b = lh.build_questions(lh.make_facts(random.Random(7)), random.Random(7))
        self.assertEqual(a, b)


class Haystack(unittest.TestCase):
    def test_every_fact_planted_in_order_and_length_hit(self):
        sentences = lh.fact_sentences(lh.make_facts(random.Random(3)))
        text = lh.build_haystack(400_000, sentences)
        self.assertEqual(len(text), 400_000)
        positions = [text.index(s) for s in sentences]
        self.assertEqual(positions, sorted(positions))
        # The correction comes after the original shipment line.
        self.assertTrue(sentences[-1].startswith("Correction"))


class Score(unittest.TestCase):
    def test_numbers_ids_and_names(self):
        self.assertTrue(lh.score("142", "142"))
        self.assertTrue(lh.score("1420", "1,420 crates"))
        self.assertFalse(lh.score("142", "There were 6 shipments, 142 crates"))
        self.assertTrue(lh.score("S417", "Shipment S417."))
        self.assertFalse(lh.score("S417", "S41"))
        self.assertTrue(lh.score("Haddad", "haddad"))
        self.assertTrue(lh.score("Haddad", "Okafor forwards to Haddad's depot: Haddad"))
        self.assertFalse(lh.score("Haddad", "Haddad forwards to Okafor"))

    def test_exact_mcnemar(self):
        self.assertEqual(lh.exact_mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(lh.exact_mcnemar(0, 6), 0.03125)


if __name__ == "__main__":
    unittest.main()
