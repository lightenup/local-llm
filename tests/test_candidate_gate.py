"""Tests for bench/candidate_gate.py's architecture check, no oMLX needed.

Run: python3 -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import candidate_gate as cg  # noqa: E402

DISCOVERY = '''
import logging
VLM_MODEL_TYPES = {
    "gemma4",
    "inkling2_loop",  # served through omlx/patches/inkling2
}
VLM_NATIVE_TEXT_MODEL_TYPES = {"flint"}
MLX_LM_TEXT_ONLY_MODEL_TYPES = {"mimo_v2"}
OTHER = {"not_a_model_type"}
DYNAMIC_MODEL_TYPES = set(sorted(VLM_MODEL_TYPES))
'''


class OmlxModelTypes(unittest.TestCase):
    def parse(self, text: str) -> set[str]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model_discovery.py"
            p.write_text(text)
            return cg.omlx_model_types(p)

    def test_reads_every_model_types_set(self):
        self.assertEqual(self.parse(DISCOVERY),
                         {"gemma4", "inkling2_loop", "flint", "mimo_v2"})

    def test_missing_or_broken_file_is_empty(self):
        self.assertEqual(cg.omlx_model_types(Path("/nonexistent/model_discovery.py")), set())
        self.assertEqual(self.parse("VLM_MODEL_TYPES = {"), set())


if __name__ == "__main__":
    unittest.main()
