"""The logprobs pieces the request tests do not reach: the P line parser, the entry it builds and the alternatives.

    python -m pytest serve/tests/test_logprobs_parsing.py -q
"""
from __future__ import annotations

import unittest

from serve.api import logprobs
from serve.api.logprobs import entry


class ParseLine(unittest.TestCase):
    def test_the_fields_read_in_order(self):
        self.assertEqual(logprobs.parse_line("7 -0.5 7:-0.5 9:-1.25".split()), (7, -0.5, [(7, -0.5), (9, -1.25)]))
        self.assertEqual(logprobs.parse_line("7 -0.5".split()), (7, -0.5, []))

    def test_a_malformed_line_is_none_not_an_error(self):
        for fields in (["7"], ["7", "x"], ["7", "-0.5", "7:zz"], ["7", "-0.5", "9:-1.25:2"], ["7", "-0.5", "no-colon"]):
            with self.subTest(fields=fields):
                self.assertIsNone(logprobs.parse_line(fields))

    def test_a_pick_id_may_be_any_int(self):
        self.assertEqual(logprobs.parse_line(["-7", "-0.5"]), (-7, -0.5, []))


class TokenOf(unittest.TestCase):
    def test_the_line_attaches_only_to_its_own_pick(self):
        parsed = logprobs.parse_line("7 -0.5 9:-1.0".split())
        self.assertEqual(logprobs.token(7, parsed).lp, (-0.5, [(9, -1.0)]))
        self.assertNotIsInstance(logprobs.token(8, parsed), logprobs.Token)
        self.assertNotIsInstance(logprobs.token(7, None), logprobs.Token)

    def test_a_token_is_its_int(self):
        t = logprobs.token(7, None)
        self.assertEqual(t + 1, 8)
        self.assertEqual((t == 7, t == 8), (True, False))


class Entry(unittest.TestCase):
    def test_the_entry_is_text_bytes_and_alternatives(self):
        class Tok:
            @staticmethod
            def token_bytes(i):
                return {5: "héllo".encode()[:3], 9: "b".encode()}[i]

        t = logprobs.Token(5)
        t.lp = (-0.5, [(5, -0.1), (9, -2.0)])
        e = entry(Tok(), t)
        self.assertEqual((e["token"], e["bytes"]), ("hé", [104, 195, 169]))
        self.assertEqual(e["top_logprobs"], [{"token": "hé", "logprob": -0.1, "bytes": [104, 195, 169]},
                                             {"token": "b", "logprob": -2.0, "bytes": [98]}])

    def test_without_token_bytes_the_text_is_decoded(self):
        class Dec:
            @staticmethod
            def decode(ids):
                return {5: "π"}.get(ids[0], "?")

        dec = Dec()
        t = logprobs.Token(5)
        t.lp = (0.0, [])
        e = entry(dec, t)
        self.assertEqual((e["token"], e["bytes"], e["logprob"]), ("π", [207, 128], 0.0))


class LogprobsPart(unittest.TestCase):
    def test_the_channels_carry_their_own_entries(self):
        part = logprobs.logprobs_part([{"a": 1}], [{"b": 2}], {1: [{"c": 3}], 0: [{"d": 4}]})
        self.assertEqual([p["a"] for p in part["content"]], [1])
        self.assertEqual([p["b"] for p in part["reasoning_content"]], [2])
        self.assertEqual(part["tool_calls"], [{"index": 0, "content": [{"d": 4}]}, {"index": 1, "content": [{"c": 3}]}])

    def test_no_reasoning_or_calls_leaves_the_keys_out(self):
        part = logprobs.logprobs_part([{}], [], {})
        self.assertEqual(part, {"content": [{}]})

    def test_empty_channels_still_carry_the_answer(self):
        self.assertEqual(logprobs.logprobs_part([], [], {}).keys(), {"content"})


if __name__ == "__main__":
    unittest.main()
