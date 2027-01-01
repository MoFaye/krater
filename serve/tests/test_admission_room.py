"""The KV-room line of the admission queue: who asks the engine for room, and when.

    python -m pytest serve/tests/test_admission_room.py -q
"""
from __future__ import annotations

import unittest

from serve.engine.slots import AdmissionQueue


class Room(unittest.TestCase):
    def test_with_nobody_waiting_any_request_may_ask(self):
        q = AdmissionQueue()
        a, b = q.arrive(), q.arrive()
        self.assertTrue(q.room_may_ask(b, 0, False), "the younger arrived but the line is empty")

    def test_the_oldest_refused_arrival_asks_first(self):
        q = AdmissionQueue()
        a, b = q.arrive(), q.arrive()
        q.room_refused(a, 0)                      # a asked and the engine had no room
        self.assertTrue(q.room_may_ask(a, 0, False) or q.room_may_ask(a, 1, False))
        self.assertFalse(q.room_may_ask(b, 1, False), "b waits while an older request is in the line")

    def test_a_refused_request_asks_again_at_the_next_slot_end(self):
        q = AdmissionQueue()
        a = q.arrive()
        q.room_may_ask(a, 0, False)
        q.room_refused(a, 5)                      # the engine had no room for a at slot end 5
        self.assertFalse(q.room_may_ask(a, 5, False), "the same slot end: not again")
        self.assertTrue(q.room_may_ask(a, 6, False), "the next slot end: ask again")
        self.assertTrue(q.room_may_ask(a, 5, True), "an idle engine may be asked at once")

    def test_the_next_oldest_takes_over_without_a_penalty(self):
        q = AdmissionQueue()
        a, b = q.arrive(), q.arrive()
        q.room_may_ask(a, 0, False)
        q.room_leave(a)                           # a was admitted (or gave up)
        self.assertTrue(q.room_may_ask(b, 0, False), "b is next and needs no slot end of its own")

    def test_leaving_someone_who_is_not_in_the_line_changes_nothing(self):
        q = AdmissionQueue()
        a = q.arrive()
        q.room_leave(a)
        self.assertTrue(q.room_may_ask(a, 0, False))
