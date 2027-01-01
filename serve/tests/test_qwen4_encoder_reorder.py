"""The Qwen4 chat encoder's tool-call bookkeeping: the call-id index, the tool-result reordering and argument normalising.

    python -m pytest serve/tests/test_qwen4_encoder_reorder.py -q
"""
from __future__ import annotations

import unittest

from serve.models.qwen4_encoding import Qwen4ChatEncoder


class IdIndex(unittest.TestCase):
    def setUp(self):
        self.idx = Qwen4ChatEncoder._tool_call_id_index

    def test_positions_are_one_based_and_first_wins(self):
        calls = [{"id": "b", "function": {"name": "f"}}, {"id": "a", "function": {"name": "g"}},
                 {"id": "b", "function": {"name": "again"}}]
        self.assertEqual(self.idx(calls), {"b": (1, "f"), "a": (2, "g")})

    def test_a_list_of_other_things_is_skipped(self):
        calls = ["junk", 7, {"function": {"name": "g"}}, {"id": "a"}]
        self.assertEqual(self.idx(calls), {"a": (4, None)})

    def test_the_function_nest_is_preferred_over_the_plain_name(self):
        self.assertEqual(self.idx([{"id": 3, "name": "n", "function": {"name": "f"}}]), {"3": (1, "f")})
        self.assertEqual(self.idx([{"id": 3, "name": "n"}]), {"3": (1, "n")})

    def test_anything_but_a_list_is_no_calls(self):
        self.assertEqual(self.idx(None), {})
        self.assertEqual(self.idx({"id": "a"}), {})


class Reorder(unittest.TestCase):
    def setUp(self):
        self.enc = Qwen4ChatEncoder()

    def reorder(self, calls, *results) -> list:
        return self.enc._reorder_tool_results(
            [{"role": "assistant", "content": "", "tool_calls": calls}, *[{"role": "tool", "content": r[1], **r[0]}
                                                                         for r in results]])

    def test_results_follow_the_call_order_and_take_its_name(self):
        calls = [{"id": "b", "function": {"name": "f"}}, {"id": "a", "function": {"name": "g"}}]
        out = self.reorder(calls, ({"tool_call_id": "a"}, "ra"), ({"tool_call_id": "b"}, "rb"))
        self.assertEqual([(m["tool_call_id"], m["content"], m["tool"]) for m in out[1:]],
                         [("b", "rb", "f"), ("a", "ra", "g")])

    def test_an_explicit_name_is_corrected_to_the_call_s(self):
        out = self.reorder([{"id": "a", "function": {"name": "g"}}], ({"tool_call_id": "a", "name": "wrong"}, "ra"))
        self.assertEqual((out[1]["tool"], out[1]["name"]), ("g", "g"))

    def test_an_unmatched_run_passes_through_untouched(self):
        out = self.reorder([{"id": "a", "function": {"name": "g"}}], ({"tool_call_id": "x"}, "r1"), ({"content": "no id"}, None))
        self.assertEqual(out[1], {"role": "tool", "tool_call_id": "x", "content": "r1"})
        self.assertEqual(out[2], {"role": "tool", "content": "no id"})

    def test_a_call_without_ids_and_without_calls_need_no_reordering(self):
        msgs = [{"role": "assistant", "content": ""}, {"role": "tool", "tool_call_id": "a", "content": "ra"}]
        out = self.enc._reorder_tool_results(msgs)
        self.assertEqual(out[1], {"role": "tool", "tool_call_id": "a", "content": "ra"})

    def test_it_is_idempotent(self):
        calls = [{"id": "b", "function": {"name": "f"}}, {"id": "a", "function": {"name": "g"}}]
        once = self.reorder(calls, ({"tool_call_id": "a"}, "ra"), ({"tool_call_id": "b"}, "rb"))
        again = self.enc._reorder_tool_results(once)
        self.assertEqual(once[1:], again[1:])


class Arguments(unittest.TestCase):
    def setUp(self):
        self.enc = Qwen4ChatEncoder()
        self.enc.strict_arguments = True

    def test_a_string_a_dict_and_a_list_of_dicts(self):
        self.assertEqual(self.enc._normalize_arguments('{"a": 1}'), [("a", 1)])
        self.assertEqual(self.enc._normalize_arguments({"a": 1, "b": 2}), [("a", 1), ("b", 2)])
        self.assertEqual(self.enc._normalize_arguments([{"a": 1}, {"a": 2, "b": 3}]), [("a", 1), ("a", 2), ("b", 3)])

    def test_none_and_the_empty_string_are_no_arguments(self):
        self.assertEqual(self.enc._normalize_arguments(None), [])
        self.assertEqual(self.enc._normalize_arguments("  "), [])

    def test_strict_refuses_what_cannot_be_arguments(self):
        for bad in ("not json", ["x"], 3):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "argument"):
                self.enc._normalize_arguments(bad)

    def test_lenient_keeps_the_raw_text_under_an_empty_key(self):
        self.enc.strict_arguments = False
        self.assertEqual(self.enc._normalize_arguments("not json"), [("", "not json")])
        self.assertEqual(self.enc._normalize_arguments(["x"]), [])


if __name__ == "__main__":
    unittest.main()
