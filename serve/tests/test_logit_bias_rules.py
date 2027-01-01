"""The `logit_bias` request field: what a bias map may say and what reaches the engine.

    python -m pytest serve/tests/test_logit_bias_rules.py -q
"""
from __future__ import annotations

import unittest

from serve.api.logit_bias import checked, engine_key, normalize


class Normalize(unittest.TestCase):
    def test_nothing_asked_is_no_bias(self):
        self.assertEqual(normalize(None), {})
        self.assertEqual(normalize({}), {})

    def test_the_map_reads(self):
        self.assertEqual(normalize({"5": -100}), {5: -100.0})
        self.assertEqual(normalize({"5": 0.5}), {5: 0.5})
        self.assertEqual(normalize({5: 1.0}), {5: 1.0})
        self.assertEqual(normalize({"05": 1.0}), {5: 1.0}, "a padded id reads as its number")

    def test_the_refusals(self):
        vocab = 128
        for bad, why in [
            ({"x": 1}, "not a token id"),
            ({True: 1}, "not a token id"),
            ({"-3": 1}, "not a token id"),
            ({"5": "a"}, "must be a number"),
            ({"5": None}, "must be a number"),
            ({"5": 101}, "must be a number"),
            ({"5": float("nan")}, "must be a number"),
            ({"999999999": 1}, "outside the model's vocabulary"),
        ]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, why.replace(" ", "\\s+")):
                    normalize(bad, vocab)

    def test_a_bias_beyond_the_vocabulary_is_refused(self):
        with self.assertRaises(ValueError):
            normalize({"500": 1.0}, 128)

    def test_without_a_vocabulary_the_id_only_must_fit_an_int(self):
        self.assertEqual(normalize({"5": 1.0}), {5: 1.0})

    def test_banning_every_token_is_refused(self):
        with self.assertRaises(ValueError):
            normalize({str(i): -100 for i in range(4)}, 4)

    def test_banning_almost_every_token_is_kept(self):
        bias = normalize({str(i): -100 for i in range(3)}, 4)
        self.assertEqual(bias, {0: -100.0, 1: -100.0, 2: -100.0})


class EngineKey(unittest.TestCase):
    def test_the_line_lists_the_ids_sorted(self):
        self.assertEqual(engine_key({5: -100.0, 2: 0.5}), " logit_bias=2:0.5,5:-100")

    def test_no_bias_is_no_line(self):
        self.assertEqual(engine_key({}), "")
        self.assertEqual(engine_key(None), "")

    def test_a_map_with_a_string_key_is_not_sent(self):
        self.assertEqual(engine_key({"5": -100.0}), "")


class Checked(unittest.TestCase):
    def test_the_mock_engine_has_no_info_so_nothing_is_judged(self):
        from serve.engine.mock import MockEngine
        from serve.util.text import ByteTokenizer
        engine = MockEngine(ByteTokenizer(), "x")
        self.assertEqual(checked({"logit_bias": {"5": 1.0}}, engine), {5: 1.0})

    def test_an_engine_that_reports_no_support_is_refused(self):
        class Engine:
            batch = 0
            info = {"context": 4096}

        with self.assertRaises(ValueError):
            checked({"logit_bias": {"5": 1.0}}, Engine())
