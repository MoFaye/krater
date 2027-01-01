"""The engine-process helpers that stay pure: the console figure parsers, the stamped stderr sink and the
`auto flags:` relay; the protocol line that survives a Windows `\r\n`."""
from __future__ import annotations

import io
import unittest

from serve.engine.process import (_number, conversation_facts, engine_line, info_kv_rooms, relay_auto_flags,
                                  stamped_writer)


class EngineLine(unittest.TestCase):
    def test_the_carriage_return_a_text_mode_pipe_puts_before_the_newline_goes(self):
        self.assertEqual(engine_line("INFO engine=basalt\r\n"), "INFO engine=basalt\n")
        self.assertEqual(engine_line("T 65\n"), "T 65\n")

    def test_a_word_is_a_number_only_when_it_is_not_bool_or_infinite(self):
        self.assertTrue(_number(1) and _number(-0.5))
        self.assertFalse(_number(True), "a bool is an int: it must not pass as a number")
        self.assertFalse(_number(float("nan")))
        self.assertFalse(_number(float("inf")))
        self.assertFalse(_number("2"))


class Facts(unittest.TestCase):
    def test_the_kv_rooms_of_the_info_line_in_order(self):
        self.assertEqual(info_kv_rooms("INFO kv=int8 kv_room=cuda0:4080218931:262144 spec=8"),
                         [("cuda0", 4080218931, 262144)])
        self.assertEqual(info_kv_rooms("INFO kv_room=cuda0:1:2 kv_room=cuda1:3:4"),
                         [("cuda0", 1, 2), ("cuda1", 3, 4)])

    def test_a_word_that_is_not_a_kv_room_is_skipped(self):
        self.assertEqual(info_kv_rooms("INFO kv_room=cuda0 no_tail kv_room=x"), [])
        self.assertEqual(info_kv_rooms("INFO kv_room=cuda0:1"), [])          # two fields only
        self.assertEqual(info_kv_rooms("INFO kv_room=:1:2"), [])             # no target
        self.assertEqual(info_kv_rooms("INFO kv_room=cuda0:many:2"), [])

    def test_the_conv_line_figures_and_their_kinds(self):
        self.assertEqual(conversation_facts("CONV parked=6 bytes=13314398618 evictions=3"),
                         {"parked": 6, "bytes": 13314398618, "evictions": 3})
        self.assertEqual(conversation_facts("CONV parked=5 bytes=1 evictions=0 restored=187342 restored_ms=912.3"),
                         {"parked": 5, "bytes": 1, "evictions": 0, "restored": 187342, "restored_ms": 912.3})
        self.assertEqual(conversation_facts("CONV parked=2 bytes=x"), {"parked": 2})   # junk is skipped
        self.assertEqual(conversation_facts("CONV"), {})


class StampedWriter(unittest.TestCase):
    def test_the_sink_puts_the_local_time_before_the_line(self):
        import re
        from serve.util.loglevel import STAMP
        log = io.StringIO()
        stamped_writer(log)("basalt generate: error: no GPU\n")
        self.assertRegex(log.getvalue(), re.escape("basalt generate: error: no GPU\n"))
        self.assertTrue(STAMP.match(log.getvalue()))

    def test_a_gone_or_closed_log_is_not_an_error(self):
        closed = io.StringIO()
        closed.close()
        stamped_writer(closed)("x\n")                                        # ValueError: I/O on a closed file


class AutoFlags(unittest.TestCase):
    def test_the_engine_names_come_out_as_the_console_s_short_ones(self):
        out = io.StringIO()
        real = relay_auto_flags.__globals__["server_line"]
        try:
            relay_auto_flags.__globals__["server_line"] = lambda text: out.write(text + "\n")
            self.assertTrue(relay_auto_flags(
                "auto flags: peer-exclusive off, resident 51.2 GB, pool-affinity all, pool-workers 15\n"))
            self.assertEqual(out.getvalue(), "[server] auto     peer-excl=off ram-experts=51.2GB pool-affinity=all pool=15\n")
        finally:
            relay_auto_flags.__globals__["server_line"] = real

    def test_any_other_line_is_not_relayed(self):
        self.assertFalse(relay_auto_flags("auto flags:"))
        self.assertFalse(relay_auto_flags("INFO engine=basalt"))


if __name__ == "__main__":
    unittest.main()
