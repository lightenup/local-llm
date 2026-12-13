"""Tests for bench/longctx_hard.py's facts, questions, haystack and scoring.

Run: python3 -m unittest discover -s tests -v
"""

import random
import re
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
        self.assertEqual(len(ships), lh.SHIPMENTS)
        self.assertEqual(len({s["id"] for s in ships}), len(ships))
        self.assertTrue(all(a != b for a, b in self.facts["forward"].items()))

    def test_questions_answer_from_the_corrected_ledger(self):
        qs = lh.build_questions(self.facts, random.Random(2))
        self.assertGreaterEqual(len(qs), 280)
        corr = self.facts["correction"]
        ledger = lh.corrected_ledger(self.facts)
        self.assertEqual([q for q in qs if q["kind"] == "correction"][0]["expected"],
                         str(corr["new"]))
        listed = [i for q in qs if q["kind"] == "list-depot" for i in q["expected"].split(", ")]
        self.assertEqual(sorted(listed), sorted(s["id"] for s in ledger))
        self.assertNotIn("list-category", {q["kind"] for q in qs})
        self.assertTrue(all(q["prompt"].endswith(lh.ASK_FORMAT) for q in qs))

    def test_no_arithmetic_or_count_kinds(self):
        # v3 dropped sums and differences, v4 counts: both failed on bare facts (§67).
        kinds = {q["kind"] for q in lh.build_questions(self.facts, random.Random(2))}
        self.assertFalse(kinds & {"sum", "difference", "depot-sum", "count", "depot-count"})

    def test_chain_names_depot_and_manager(self):
        qs = lh.build_questions(self.facts, random.Random(2))
        for q in qs:
            if q["kind"] == "chain":
                depot, manager = q["expected"].split(", ")
                self.assertEqual(self.facts["manager"][depot], manager)

    def test_single_shipment_questions_carry_depth(self):
        _, qs, _ = lh.haystack_set(0)
        for q in qs:
            if q["kind"] in ("chain", "two-hop", "correction"):
                self.assertTrue(0.0 < q["depth"] < 1.0, q)

    def test_haystacks_differ_and_repeat(self):
        a, b = lh.haystack_set(0), lh.haystack_set(1)
        self.assertNotEqual(a[2], b[2])
        self.assertEqual(lh.haystack_set(0), a)
        total = sum(len(lh.haystack_set(h)[1]) for h in range(lh.HAYSTACKS))
        self.assertGreaterEqual(total, 850)

    def test_correction_keeps_quantities_distinct(self):
        for seed in range(50):
            f = lh.make_facts(random.Random(seed))
            cat = f["correction"]["category"]
            qtys = [s["qty"] for s in lh.corrected_ledger(f) if s["category"] == cat]
            self.assertEqual(len(qtys), len(set(qtys)), seed)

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


class Control(unittest.TestCase):
    def test_control_keeps_the_sections_and_drops_the_filler(self):
        sentences = lh.fact_sentences(lh.make_facts(random.Random(3)))
        full = lh.build_haystack(400_000, sentences)
        bare = lh.build_haystack(0, sentences, filler=False)
        self.assertNotIn(lh.lq.FILLER.strip()[:30], bare)
        for head in re.findall(r"\[section \d+\]", bare):
            self.assertIn(head, full)
        self.assertEqual([bare.index(s) for s in sentences],
                         sorted(bare.index(s) for s in sentences))


class Score(unittest.TestCase):
    def test_numbers_ids_and_names(self):
        self.assertTrue(lh.score("142", "142"))
        self.assertTrue(lh.score("1420", "1,420 crates"))
        self.assertTrue(lh.score("142", "Six shipments: 20 + 30 + 92 = 142"))
        self.assertFalse(lh.score("142", "142 in total, or 140 after the correction"))
        self.assertTrue(lh.score("S417", "Shipment S417."))
        self.assertFalse(lh.score("S417", "S41"))
        self.assertTrue(lh.score("Haddad", "haddad"))
        self.assertTrue(lh.score("Haddad", "Okafor forwards to Haddad's depot: Haddad"))
        self.assertFalse(lh.score("Haddad", "Haddad forwards to Okafor"))
        self.assertTrue(lh.score("Dunmere", "Aldwick has 12, Dunmere 40: Dunmere"))

    def test_sets(self):
        self.assertTrue(lh.score("S101, S202", "S202, S101", "list-depot"))
        self.assertFalse(lh.score("S101, S202", "S101", "list-depot"))
        self.assertFalse(lh.score("S101, S202", "S101, S202, S303", "list-depot"))
        self.assertTrue(lh.score("Aldwick, Dunmere", "Dunmere and Aldwick", "depots-of"))
        self.assertTrue(lh.score("gasket kits, pump seals", "Pump seals, gasket kit",
                                 "categories-at"))
        self.assertFalse(lh.score("pump seals", "pump seals, torque sensors", "categories-at"))

    def test_answer_line_decides(self):
        # v4 credited a wrong first answer corrected later, and penalised a
        # right one explained after (§68); the Answer line is the reply's own.
        self.assertTrue(lh.score("S1", "**S1**: 56 crates\n(S2 was corrected)\nAnswer: S1"))
        self.assertFalse(lh.score("Calloway, Sato",
                                  "Answer: Aldwick, Brennan\nforwarded to Calloway, Sato", "chain"))
        self.assertTrue(lh.score("Calloway, Sato", "Aldwick, no.\n**Answer:** Calloway, Sato",
                                 "chain"))
        self.assertTrue(lh.score("S1, S2", "S9 is not one.\nAnswer: S2, S1", "list-depot"))
        self.assertIsNone(lh.answer_line("S1"))
        self.assertTrue(lh.score("S1", "S1"))  # no line: the whole reply is read

    def test_chain_needs_both_parts(self):
        self.assertTrue(lh.score("Fernhill, Sato", "Fernhill, Sato", "chain"))
        self.assertTrue(lh.score("Fernhill, Sato",
                                 "S1 went to Aldwick (Okafor), forwarded to Fernhill: Sato", "chain"))
        self.assertFalse(lh.score("Fernhill, Sato", "Dunmere, Sato", "chain"))
        self.assertFalse(lh.score("Fernhill, Sato", "Fernhill, Okafor", "chain"))

    def test_overlap(self):
        self.assertEqual(lh.overlap("S1, S2, S3, S4", "S1, S2, S9"), (0.667, 0.5))
        self.assertEqual(lh.overlap("S1, S2", "S7 first\nAnswer: S1, S2"), (1.0, 1.0))
        self.assertEqual(lh.overlap("S1", "nothing"), (0.0, 0.0))

    def test_summary_reads_drop_from_control(self):
        rows = [{"target_tokens": L, "kind": "chain", "correct": c, "prompt_tokens": L}
                for L, c in ((0, True), (0, True), (1000, True), (1000, False))]
        s = lh.summarize(rows)
        self.assertEqual(s["overall"], {"correct": 1, "asked": 2})
        self.assertEqual(s["drop"]["1000"]["chain"], 0.5)

    def test_capped_answer_scores_wrong(self):
        # v6: a reply stopped at the cap never gave its answer (§69).
        q = {"expected": "S1", "kind": "largest"}
        done = {"ok": True, "finish_reason": "stop"}
        self.assertTrue(lh.scored(done, q, "Answer: S1"))
        self.assertFalse(lh.scored({**done, "finish_reason": "length"}, q, "Answer: S1"))
        self.assertFalse(lh.scored({**done, "ok": False}, q, "Answer: S1"))

    def test_exact_mcnemar(self):
        self.assertEqual(lh.exact_mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(lh.exact_mcnemar(0, 6), 0.03125)


class Request(unittest.TestCase):
    """v6 asks through a LiteLLM entry and sends no sampling fields (D11)."""

    def test_no_sampling_fields(self):
        seen = {}

        class Chat:
            def timed_chat(self, messages, model, **kw):
                seen.update(kw, model=model)
                return {"text": "Answer: S1", "prompt_tokens": 9, "cached_tokens": 0,
                        "wall_s": 0.1, "finish_reason": "stop"}

        r = lh.ask(Chat(), "bench-qwen-long", [], "q")
        self.assertTrue(r["ok"])
        self.assertEqual(seen["model"], "bench-qwen-long")
        self.assertEqual(seen["max_tokens"], lh.MAX_TOKENS)
        for f in ("temperature", "top_p", "top_k", "chat_template_kwargs", "presence_penalty"):
            self.assertNotIn(f, seen)

    def test_client_points_at_litellm_with_the_bench_key(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"LITELLM_BENCH_KEY": "k",
                                          "LITELLM_BENCH_BASE": "http://h:4000/v1"}):
            c = lh.litellm_client()
        self.assertEqual((c.base, c.api_key), ("http://h:4000", "k"))

    def test_profile_snapshot(self):
        class O:
            def list_profiles(self, model):
                return [{"name": "longctx", "api_name": "qwen-long",
                         "settings": {"temperature": 0.7}}]
        snap = lh.profile_snapshot(O(), "m", "qwen-long")
        self.assertEqual(snap["settings"], {"temperature": 0.7})
        self.assertEqual(lh.profile_snapshot(O(), "m", "nope"), {})


if __name__ == "__main__":
    unittest.main()
