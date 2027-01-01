"""The sampler reference's pure math, against hand-computed expectations and independent properties: top_k's
width, min_p's floor, top_p's prefix mass, typical's ordering, xtc's ban on the removed tokens, the dynamic
temperature's entropy scale, and the whole chain's sums and argmax on a seeded row.
"""
from __future__ import annotations

import math
import random
import unittest

from tools.koboldcpp_sampler_reference import (Case, XTC_BAN, entropy_temp, min_p, reference, smooth, softmax,
                                               tail_free, temperature, top_a, top_k, top_p, typical, xtc)

ROW = [1.0, 0.0, -1.0, 0.5]


def cands(logits):
    return list(enumerate(logits))


class Steps(unittest.TestCase):
    def test_softmax_normalizes_and_keeps_the_max(self):
        p, s = softmax([(0, 1.0), (1, 0.0)], True)
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertAlmostEqual(p[0] / p[1], math.e, places=12)
        self.assertTrue(s)

    def test_top_k_keeps_k(self):
        cs = cands([5, 4, 3, 2, 1])
        self.assertEqual([i for i, _ in top_k(cs, 2)], [0, 1])
        self.assertEqual(top_k(cs, 0), cs)                      # 0 keeps all
        self.assertEqual(top_k(cs, 9), cs)

    def test_top_p_keeps_the_smallest_prefix_past_the_mass(self):
        cs = cands([10.0, 5.0, 0.0])                            # p ~ [0.993, 0.007, ~0]
        self.assertEqual([i for i, _ in top_p(cs, 0.99, True)[0]], [0])
        self.assertEqual([i for i, _ in top_p(cs, 0.999, True)[0]], [0, 1])
        self.assertIs(top_p(cs, 1.0, True)[0], cs)               # 1 is off

    def test_min_p_uses_the_floor_on_the_sorted_list(self):
        cs = cands([4.0, 2.0, 0.0])                              # p_max = 0.867
        self.assertEqual([i for i, _ in min_p(cs, 0.5, True)[0]], [0])
        cs = cands([4.0, 3.5, 0.0])                               # the floor keeps the two above it
        self.assertEqual([i for i, _ in min_p(cs, 0.5, True)[0]], [0, 1])

    def test_min_p_on_an_unsorted_list_uses_the_raw_logits(self):
        cs = cands([0.0, 4.0, 2.0])                               # not sorted
        kept, s = min_p(cs, 0.5, False)                           # floor = max + ln 0.5 = 3.31
        self.assertEqual([i for i, _ in kept], [1])
        self.assertFalse(s)

    def test_typical_keeps_the_least_surprising_until_the_mass(self):
        cs = cands([0.0, 0.0, 10.0])                              # a spike: the rest is typical
        kept, s = typical(cs, 0.9, True)
        self.assertEqual([i for i, _ in kept], [2])               # the spike is the least surprising of all
        self.assertFalse(s)                                       # typical returns an unsorted list

    def test_tail_free_cuts_at_the_second_difference(self):
        cs = cands([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])               # an even tail: the sum passes z late
        kept, _ = tail_free(cs, 0.9, True)
        self.assertEqual(len(kept), 3)                            # the third step of the running sum cuts
        spiky = cands([3.0, 2.0, 1.0, 0.0, 0.0, 0.0])             # a spike: d2[0] = 0.63 passes z at once
        self.assertEqual(len(tail_free(spiky, 0.3, True)[0]), 1)
        self.assertIs(tail_free(cs, 1.0, True)[0], cs)            # 1 is off

    def test_top_a_uses_p_max_squared(self):
        cs = cands([4.0, 3.0, 0.0])                               # p0 = 0.717
        self.assertEqual([i for i, _ in top_a(cs, 0.5, True)[0]], [0, 1])   # thr 0.257 keeps p1 = 0.263
        self.assertEqual([i for i, _ in top_a(cs, 0.9, True)[0]], [0])      # thr 0.463 cuts at 1

    def test_xtc_bans_the_tokens_above_the_cut_but_one(self):
        # p = [0.78, 0.11, 0.04, 0.04, 0.04] at thresh 0.05: the first p below it is at index 2, so the tokens
        # above it go (only token 0) and the one just above the cut (token 1) stays unbanned
        cs = cands([3.0, 1.0, 0.0, 0.0, 0.0])
        kept, s = xtc(cs, 0.05, True, True)
        self.assertFalse(s)
        banned = [(i, l) for i, l in kept if l < -100.0]
        unbanned = [(i, l) for i, l in kept if l >= -100.0]
        self.assertEqual(len(unbanned), 4)
        self.assertEqual([i for i, _ in banned], [0])            # only the most likely token is banned
        self.assertAlmostEqual(banned[0][1], 3.0 + XTC_BAN)      # its logit takes the ban
        self.assertAlmostEqual(unbanned[0][1], 1.0)               # the others keep their logits
        self.assertIs(xtc(cs, 0.6, True, True)[0], cs)           # above 0.5 the step is off

    def test_the_temperature_preserves_the_order_and_the_smoothing_flattens(self):
        cs = cands([2.0, 1.0, 0.0])
        out = temperature(cs, 0.5, 0.0, 1.0)
        self.assertEqual([i for i, _ in out], [0, 1, 2])
        self.assertAlmostEqual(out[0][1], 4.0)
        flat = smooth(cs, 0.5, 1.0)
        self.assertEqual([i for i, _ in flat], [0, 1, 2])
        self.assertGreater(flat[1][1], 1.0)                      # the middle logit gains, h stays put
        self.assertAlmostEqual(flat[2][1], 0.0, places=9)         # h - (k*f*h^2): k = (3-1)/2 = 1 -> 0

    def test_the_dynamic_temperature_scales_by_the_entropy(self):
        cs = cands([2.0, 1.0, 0.0, -1.0])
        out = entropy_temp(cs, 0.5, 1.5, 1.0, 0.0, 1.0)
        self.assertEqual([i for i, _ in out], [0, 1, 2, 3])
        t = 0.5 + (1.5 - 0.5) * entropy_rate(cs)
        self.assertAlmostEqual(out[0][1], 2.0 / t, places=12)


def entropy_rate(cs):
    """ent / h_max for the list, as entropy_temp takes it."""
    m = max(l for _, l in cs)
    e = [math.exp(l - m) for _, l in cs]
    s = sum(e)
    p = [x / s for x in e]
    ent = -sum(x * math.log(x) for x in p if x > 0.0)
    return ent / -math.log(1.0 / len(cs))


class Chain(unittest.TestCase):
    def test_the_distribution_sums_to_one_and_keeps_the_argmax(self):
        rng = random.Random(7)
        logits = [rng.gauss(0.0, 1.0) for _ in range(60)]
        for i in range(6):
            logits[i] += 3.0 + 1.5 * (6 - i) / 6
        case = Case("five of six", logits, top_a=0.1, tfs=0.9, typical=0.8, top_p=0.95, min_p=0.02,
                    smooth_factor=0.2, top_k=40)              # no xtc: with it, the head collapses to one token
        dist = reference(case)
        self.assertEqual(len(dist), case.n)
        self.assertAlmostEqual(sum(dist), 1.0, places=12)
        self.assertEqual(dist.index(max(dist)), sorted(range(len(logits)), key=lambda i: -logits[i])[0])
        self.assertAlmostEqual(max(dist), dist[dist.index(max(dist))], places=12)  # the top logit keeps the top

    def test_a_temperature_of_zero_keeps_one_token(self):
        case = Case("hot", [1.0, 0.0], temperature=0.0)
        dist = reference(case)
        self.assertAlmostEqual(dist[0], 1.0, places=12)
        self.assertAlmostEqual(dist[1], 0.0, places=12)

    def test_xtc_with_a_full_roll_keeps_only_the_tokens_the_threshold_leaves(self):
        # the first probability under the threshold is token 1, so nothing is banned (last <= 1) and the
        # temperature's distribution stands
        base = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        case = Case("xtc", base, xtc_prob=1.0, xtc_thresh=0.2, top_k=0)
        dist = reference(case)
        self.assertAlmostEqual(sum(dist), 1.0, places=12)
        self.assertAlmostEqual(dist[0], 0.8007, places=3)        # softmax of [3, 0, 0, 0, 0, 0]
        self.assertTrue(all(dist[i] > 0.0 for i in range(6)))

    def test_xtc_bans_the_head_when_the_threshold_cuts_deeper(self):
        base = [3.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        case = Case("xtc deep", base, xtc_prob=1.0, xtc_thresh=0.05, top_k=0)
        dist = reference(case)
        self.assertAlmostEqual(dist[0], 0.0, places=6)           # token 0 is banned: it has no probability
        self.assertGreater(dist[1], dist[2])                     # token 1 keeps its edge
        self.assertAlmostEqual(sum(dist), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
