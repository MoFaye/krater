"""The GPU-state checkpoint and the engine-lifespan process helpers: suspend refuses where the driver cannot, the
reaper ends the engine processes it started, and a reaped child keeps its exit status."""
from __future__ import annotations

import subprocess
import sys
import unittest

from serve.engine.lifeline import _children, _remember, popen, reap
from serve.engine.suspend import available, resume, suspend

SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]


class SuspendRefusals(unittest.TestCase):
    """Without the driver's checkpoint API (everywhere off Linux, or Linux without it) the answer is a refusal, and
    the engine process runs on: the server then unloads it instead."""

    def test_the_refusal_names_its_reason_and_the_engine_runs_on(self):
        if available():
            self.skipTest("the driver's checkpoint API is here: nothing to refuse")
        self.assertEqual(suspend(1), "the driver cannot suspend a process here")
        self.assertEqual(resume(1), "the driver cannot resume a process here")


class Reaper(unittest.TestCase):
    def tearDown(self):
        reap(grace=2.0)

    def test_the_reaper_ends_what_popen_started_and_counts_it(self):
        child = popen(SLEEPER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertIsNone(child.poll())                       # the sleeper is alive: the start went through it
        self.assertIn(child, _children)
        self.assertEqual(reap(grace=2.0), 1)
        self.assertIsNotNone(child.poll())                    # the reaper took it down

    def test_a_child_that_has_ended_already_is_not_counted(self):
        child = popen([sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertIsNotNone(child.wait(timeout=30))
        self.assertEqual(reap(grace=2.0), 0)
        _children[:] = []                                     # the poll the reaper saw came back non-None

    def test_the_count_is_what_was_still_running(self):
        self.assertEqual(reap(grace=0.0), 0)                  # nothing this test started: nothing to reap
        fast = popen([sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        fast.wait(timeout=30)
        slow = popen(SLEEPER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(reap(grace=2.0), 1)                  # only the sleeper was still running
        self.assertIsNotNone(slow.poll())


if __name__ == "__main__":
    unittest.main()
