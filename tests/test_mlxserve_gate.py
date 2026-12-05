"""Tests for bench/mlxserve_gate.py's stream parsing and rate, no server needed.

Run: python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import mlxserve_gate as mg  # noqa: E402


class SseEvents(unittest.TestCase):
    def test_reads_payloads_up_to_done(self):
        lines = [b'data: {"a": 1}\n', b"\n", b": keep-alive\n",
                 b'data: {"b": 2}\n', b"data: [DONE]\n", b'data: {"c": 3}\n']
        self.assertEqual(list(mg.sse_events(lines)), [{"a": 1}, {"b": 2}])

    def test_skips_broken_json(self):
        self.assertEqual(list(mg.sse_events(["data: {nope", 'data: {"x": 0}'])),
                         [{"x": 0}])


class ModelIds(unittest.TestCase):
    def test_parsed_list(self):
        self.assertEqual(mg.model_ids({"data": [{"id": "a"}, {"id": "b"}]}), ["a", "b"])

    def test_raw_text_when_the_server_sends_broken_json(self):
        raw = '{"object":"list","data":[{"id":"Flash","object":"model","x":{}}}]}'
        self.assertEqual(mg.model_ids({"raw": raw}), ["Flash"])


class DecodeRate(unittest.TestCase):
    def test_tokens_after_the_first_over_time_after_the_first(self):
        self.assertEqual(mg.decode_rate(513, 2.0, 10.0), 64.0)

    def test_short_or_unknown_generation_has_no_rate(self):
        # §27: a rate over two tokens is not a rate
        self.assertIsNone(mg.decode_rate(2, 1.0, 1.1))
        self.assertIsNone(mg.decode_rate(None, 1.0, 5.0))
        self.assertIsNone(mg.decode_rate(512, None, 5.0))


if __name__ == "__main__":
    unittest.main()
