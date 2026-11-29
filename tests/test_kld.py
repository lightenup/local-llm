"""bench/kld.py: the top-K KL formula and the summary, without MLX."""

import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import kld  # noqa: E402


def log_softmax(xs):
    z = math.log(sum(math.exp(x) for x in xs))
    return [x - z for x in xs]


class KlTopKTests(unittest.TestCase):
    def test_identical_distributions_give_zero(self):
        lp = log_softmax([3.0, 1.0, 0.5, -2.0, -4.0])
        self.assertAlmostEqual(kld.kl_topk(lp[:3], lp[:3]), 0.0, places=12)

    def test_full_vocabulary_matches_exact_kl(self):
        p = log_softmax([2.0, 1.0, 0.0])
        q = log_softmax([1.0, 1.5, -0.5])
        exact = sum(math.exp(a) * (a - b) for a, b in zip(p, q))
        self.assertAlmostEqual(kld.kl_topk(p, q), exact, places=12)

    def test_top_k_is_a_lower_bound_on_exact_kl(self):
        rng = random.Random(1)
        for _ in range(50):
            logits = [rng.gauss(0, 2) for _ in range(200)]
            p = log_softmax(logits)
            q = log_softmax([x + rng.gauss(0, 0.5) for x in logits])
            top = sorted(range(200), key=lambda i: -p[i])[:16]
            approx = kld.kl_topk([p[i] for i in top], [q[i] for i in top])
            exact = sum(math.exp(a) * (a - b) for a, b in zip(p, q))
            self.assertGreaterEqual(approx, -1e-12)
            self.assertLessEqual(approx, exact + 1e-9)

    def test_tail_bucket_counts_mass_moved_out_of_the_top(self):
        # ref puts 0.9 on its top token; the candidate moves most of it away
        ref = [math.log(0.9)]
        cand = [math.log(0.1)]
        expected = 0.9 * math.log(0.9 / 0.1) + 0.1 * math.log(0.1 / 0.9)
        self.assertAlmostEqual(kld.kl_topk(ref, cand), expected, places=12)


class SummaryTests(unittest.TestCase):
    def test_percentile_nearest_rank(self):
        vals = list(range(1, 101))
        self.assertEqual(kld.percentile(vals, 0.5), 50)
        self.assertEqual(kld.percentile(vals, 0.99), 99)
        self.assertEqual(kld.percentile(vals, 1.0), 100)

    def test_summarise_fields(self):
        s = kld.summarise([0.0, 0.1, 0.2, 0.3], [True, True, False, True],
                          [0.0, 0.1, -0.1, 0.0])
        self.assertEqual(s["positions"], 4)
        self.assertAlmostEqual(s["kl_mean"], 0.15)
        self.assertAlmostEqual(s["top1_agree"], 0.75)
        self.assertAlmostEqual(s["dnll"], 0.0)
        self.assertEqual(s["kl_max"], 0.3)


if __name__ == "__main__":
    unittest.main()
