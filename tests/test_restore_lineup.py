"""Tests for bench/restore_lineup.py, the shared end-of-round restore.

- a 409 "already loading" waits for that load; it is no failure and no reload
- a real load failure reloads, but only once llm_queue is idle, then retries
- with no failure there is no reload at all
- a queue that never idles still gets the reload after the wait cap
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import restore_lineup as rl  # noqa: E402
from omlx_client import OmlxError  # noqa: E402


class FakeOmlx:
    def __init__(self, fail=(), loading=()):
        self.loaded, self.fail, self.loading = set(), set(fail), set(loading)
        self.calls = []

    def load(self, m):
        self.calls.append(("load", m))
        if m in self.loading:
            self.loading.discard(m)
            self.pending = m
            raise OmlxError(f"POST /admin/api/models/{m}/load -> 409: "
                            '{"detail":"Model is already loading: %s"}' % m)
        if m in self.fail:
            raise OmlxError(f"POST /admin/api/models/{m}/load -> 500: cached failure")
        self.loaded.add(m)

    def models(self):
        if getattr(self, "pending", None):     # the other caller's load lands
            self.loaded.add(self.pending)
            self.pending = None
        return [{"id": m, "loaded": True} for m in self.loaded]

    def post(self, path, body=None, **kw):
        self.calls.append(("post", path))
        if path == "/admin/api/reload":
            self.fail.clear()
            return {"status": "ok"}


class Clock:
    def __init__(self):
        self.t = 0.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def queue(states):
    """A queue_status stub returning the given snapshots, the last one repeating."""
    it = iter(states)
    last = {}

    def status():
        nonlocal last
        last = next(it, last)
        return last
    return status


IDLE = {"running": None, "depth": 0}
BUSY = {"running": "gemma:g4m-agent", "depth": 2}
LINEUP = ("A", "B")


class RestoreTests(unittest.TestCase):

    def run_restore(self, o, q=queue([IDLE])):
        c = Clock()
        loaded = rl.restore(o, LINEUP, queue_status=q, sleep=c.sleep, clock=c.time,
                            log=lambda *a: None)
        return loaded, c

    def test_already_loading_waits_without_reload(self):
        o = FakeOmlx(loading={"A"})
        loaded, _ = self.run_restore(o)
        self.assertEqual(set(loaded), {"A", "B"})
        self.assertNotIn(("post", "/admin/api/reload"), o.calls)

    def test_no_failure_no_reload(self):
        o = FakeOmlx()
        self.run_restore(o)
        self.assertNotIn(("post", "/admin/api/reload"), o.calls)

    def test_failure_reloads_after_queue_idles(self):
        o = FakeOmlx(fail={"B"})
        loaded, c = self.run_restore(o, queue([BUSY, BUSY, IDLE]))
        self.assertIn(("post", "/admin/api/reload"), o.calls)
        self.assertGreater(c.t, 0, "reloaded without waiting for the queue")
        self.assertEqual(set(loaded), {"A", "B"})
        self.assertEqual(o.calls[-1], ("load", "B"))

    def test_busy_queue_still_reloads_after_cap(self):
        o = FakeOmlx(fail={"B"})
        _, c = self.run_restore(o, queue([BUSY]))
        self.assertIn(("post", "/admin/api/reload"), o.calls)
        self.assertGreaterEqual(c.t, rl.IDLE_WAIT)

    def test_unreachable_queue_counts_as_idle(self):
        def down():
            raise OSError("connection refused")
        o = FakeOmlx(fail={"B"})
        _, c = self.run_restore(o, down)
        self.assertIn(("post", "/admin/api/reload"), o.calls)
        self.assertEqual(c.t, 0)


if __name__ == "__main__":
    unittest.main()
