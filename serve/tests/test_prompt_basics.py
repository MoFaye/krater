"""The text prompt's own arithmetic: the estimate, the settled cap, the byte words and the priming of a stream.

    python -m pytest serve/tests/test_prompt_basics.py -q
"""
from __future__ import annotations

import unittest

from serve import prompt
from serve.util.text import ByteTokenizer


def counted(tok, text: str, n: int, max_new: int) -> prompt.PromptText:
    p = prompt.PromptText(tok, text)
    p.set_counted(n, max_new)
    return p


class Estimate(unittest.TestCase):
    def test_uncounted_lengths_are_at_least_one_token(self):
        self.assertEqual(len(prompt.PromptText(ByteTokenizer(), "12345678")), 2)
        self.assertEqual(len(prompt.PromptText(ByteTokenizer(), "x")), 1)
        self.assertEqual(len(prompt.PromptText(ByteTokenizer(), "")), 1)

    def test_a_counted_prompt_is_its_count(self):
        self.assertEqual(len(counted(ByteTokenizer(), "abc", 17, 8)), 17)


class Tail(unittest.TestCase):
    def test_the_tail_is_tokenized_after_the_body(self):
        p = prompt.PromptText(ByteTokenizer(), "hello world", tail=" world")
        self.assertEqual((p.body, p.tail), ("hello", " world"))
        ids = p.ids()
        self.assertEqual(ids, ByteTokenizer().encode("hello", parse_special=True)
                         + ByteTokenizer().encode(" world", parse_special=True))
        self.assertEqual(p.ids(), ids, "ids are cached")


class Settle(unittest.TestCase):
    def test_a_cap_inside_the_room_passes(self):
        p = prompt.PromptText(ByteTokenizer(), "abc")
        self.assertEqual(p.settle(10, 82, 100), 82)
        self.assertEqual(p.max_new, 82)

    def test_clipping_cuts_the_cap_to_the_room(self):
        p = prompt.PromptText(ByteTokenizer(), "abc", clip=True)
        self.assertEqual(p.settle(10, 100, 64), 64 - prompt.CTX_SLACK - 10)

    def test_no_room_to_answer_refuses_even_clipped(self):
        p = prompt.PromptText(ByteTokenizer(), "abc", clip=True)
        with self.assertRaisesRegex(ValueError, "leaves no room"):
            p.settle(4000, 100, 4000)

    def test_overflow_names_the_smaller_cap(self):
        p = prompt.PromptText(ByteTokenizer(), "abc")
        with self.assertRaisesRegex(ValueError, "at most 82 here"):
            p.settle(10, 200, 100)

    def test_a_kv_room_error_keeps_the_pools_reason(self):
        self.assertEqual(str(prompt.kv_room_error("the pool is full")),
                         "request exceeds the context window: the pool is full; requests are never truncated")

    def test_the_refusals_read_as_request_errors(self):
        with self.assertRaises(ValueError):
            raise prompt.room_error(100, 120)
        self.assertIn("requests are never truncated", str(prompt.room_error(100, 120)))


class Words(unittest.TestCase):
    def test_spans_and_cuts_are_byte_offsets_of_the_text(self):
        p = prompt.PromptText(ByteTokenizer(), "abcdefg", plain=[(0, 3)], cuts=[4])
        self.assertEqual(p.byte_spans(), [(0, 3)])
        self.assertEqual(p.byte_cuts(), [4])
        self.assertEqual(p.header_words(), " plain=0:3 cut=4")

    def test_multibyte_positions_shift_by_their_own_bytes(self):
        p = prompt.PromptText(ByteTokenizer(), "áé😀x", plain=[(1, 3)], cuts=[2])
        self.assertEqual(p.byte_spans(), [(2, 8)])        # 😀 is 2 past its own start byte
        self.assertEqual(p.byte_cuts(), [4])


class Explain(unittest.TestCase):
    def test_the_coded_errors_become_the_apis_words_and_the_count(self):
        p = prompt.PromptText(ByteTokenizer(), "hi")
        self.assertIn("prompt (100 tokens) + max tokens (20) exceeds the context (128)",
                      p.explain("context_overflow prompt=100 max_new=20 context=128: prompt (100 tokens) "
                                "+ max_new (20) exceeds the context (128)"))
        self.assertEqual(p.n, 100)
        self.assertIn("leaves no room", p.explain("context_no_room prompt=90 context=100: no room"))
        self.assertEqual(p.n, 90)
        self.assertIn("pool full", p.explain("context_kv_room prompt=50: pool full"))
        self.assertEqual(p.n, 50)

    def test_a_slot_overflow_is_left_to_the_id_path_and_a_plain_word_shown_as_is(self):
        p = prompt.PromptText(ByteTokenizer(), "hi")
        self.assertIn("slot", p.explain("ERR context_overflow prompt=1 max_new=1 context=9 slot=3: no room in slot 3"))
        self.assertEqual(p.explain("a bare failure"), "a bare failure")


class Priming(unittest.TestCase):
    def test_events_await_the_count_then_replay_in_order(self):
        tok = ByteTokenizer()
        p = prompt.PromptText(tok, "zz")

        class Events:
            def __init__(self):
                self.i, self.closed = 0, False

            def __iter__(self):
                return self

            def __next__(self):
                self.i += 1
                if self.i == 2:
                    p.set_counted(3, 20)
                    return "pt"
                if self.i <= 4:
                    return f"t{self.i}"
                raise StopIteration

            def close(self):
                self.closed = True

        ev = Events()
        self.assertEqual(list(prompt.primed(ev, p)), ["t1", "pt", "t3", "t4"])

    def test_a_text_prompt_that_never_gets_counted_ends_with_the_stream(self):
        tok = ByteTokenizer()
        p = prompt.PromptText(tok, "zz")
        closed = []

        def events():
            try:
                yield "a"
                yield "b"
            finally:
                closed.append(True)

        it = prompt.primed(events(), p)
        self.assertEqual((next(it), next(it)), ("a", "b"))
        with self.assertRaises(StopIteration):
            next(it)
        self.assertEqual(closed, [True])

    def test_a_failure_before_the_count_is_raised_immediately(self):
        tok = ByteTokenizer()
        p = prompt.PromptText(tok, "zz")
        closed = []

        def events():
            try:
                yield "a"
                raise ValueError("the engine failed the count")
            finally:
                closed.append(True)

        with self.assertRaisesRegex(ValueError, "failed the count"):
            list(prompt.primed(events(), p))
        self.assertEqual(closed, [True])

    def test_what_the_prompt_is_not(self):
        self.assertTrue(prompt.tokens_known(counted(ByteTokenizer(), "x", 1, 1)))
        self.assertFalse(prompt.tokens_known(prompt.PromptText(ByteTokenizer(), "x")))
        self.assertTrue(prompt.tokens_known([1, 2]), "an id prompt needs no count")
        g = (x for x in (1, 2))
        self.assertIs(prompt.primed(g, [1, 2]), g)


if __name__ == "__main__":
    unittest.main()
