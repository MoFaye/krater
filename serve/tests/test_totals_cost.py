"""The costing side of the totals file: the price split between cache write and hit, and closing a window.

    python -m pytest serve/tests/test_totals_cost.py -q
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

from serve.totals import totals_cost, totals_path_of, totals_reset_file, totals_with_cost


class Cost(unittest.TestCase):
    def test_the_plain_price_counts_every_token(self):
        totals = {"prompt": 1000, "reused": 400, "written": 500}
        # 1000 input at $3/M + 500 output at $4/M
        self.assertAlmostEqual(totals_cost(totals, 3.0, 4.0), (1000 * 3 + 500 * 4) / 1e6)

    def test_reused_tokens_pay_the_cache_price(self):
        totals = {"prompt": 1000, "reused": 400, "written": 0}
        # 600 fresh at $2/M + 400 reused at $1/M
        self.assertAlmostEqual(totals_cost(totals, 2.0, 0.0, cache_write_per_million=2.0, cache_hit_per_million=1.0),
                               (600 * 2 + 400 * 1) / 1e6)

    def test_without_a_cache_price_reused_tokens_pay_the_input_price(self):
        totals = {"prompt": 1000, "reused": 400, "written": 0}
        self.assertAlmostEqual(totals_cost(totals, 2.0, 0.0),
                               totals_cost(totals, 2.0, 0.0, cache_write_per_million=2.0, cache_hit_per_million=2.0))

    def test_more_reused_than_prompt_cannot_go_negative(self):
        totals = {"prompt": 100, "reused": 400, "written": 10}
        # held = min(reused, prompt) = 100: 0 fresh + 100 cache-hit + 10 written
        self.assertAlmostEqual(totals_cost(totals, 2.0, 2.0, cache_write_per_million=2.0, cache_hit_per_million=1.0),
                               (0 * 2 + 100 * 1 + 10 * 2) / 1e6)

    def test_metrics_report_names_its_rates(self):
        totals = totals_with_cost({"prompt": 1000, "reused": 400, "written": 500}, 3.0, 4.0,
                                  cache_write_per_million=2.0, cache_hit_per_million=1.0)
        self.assertEqual(totals["cost_input_per_million"], 3.0)
        self.assertEqual(totals["cost_output_per_million"], 4.0)
        self.assertEqual(totals["cost_cache_write_per_million"], 2.0)
        self.assertEqual(totals["cost_cache_hit_per_million"], 1.0)
        self.assertEqual(totals["cost_usd"], round((600 * 2 + 400 * 1 + 500 * 4) / 1e6, 4))


class Window(unittest.TestCase):
    def test_closing_a_window_moves_the_file_aside(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.totals.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{}")
            prev = totals_reset_file(path)
            self.assertEqual(prev.name, "x.totals.prev.json")
            self.assertFalse(os.path.exists(path))
            self.assertTrue(os.path.exists(prev))

    def test_nothing_to_close(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(totals_reset_file(os.path.join(d, "x.totals.json")))


class Paths(unittest.TestCase):
    def test_off_and_given(self):
        self.assertIsNone(totals_path_of("none", "cfg.json"))
        self.assertIsNone(totals_path_of("off", "cfg.json"))
        self.assertEqual(totals_path_of("/t/x.json", None), "/t/x.json")
        self.assertEqual(Path(totals_path_of(None, "/c/cfg.json")).name, "cfg.totals.json")
        self.assertIsNone(totals_path_of(None, None))
