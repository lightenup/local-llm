"""bench/doctor.py: a check that raises Skip counts as a pass, and the 8-bit
engine check skips while Flash-Next holds the memory instead of failing (the
2026-12-10 alert: oMLX refused the 8-bit with a 507 beside Flash-Next).

Run: python3 -m unittest tests.test_doctor
"""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import doctor  # noqa: E402
from omlx_client import OmlxError  # noqa: E402


class FakeOmlx:
    """Just enough of Omlx for the engine-serving check."""

    def __init__(self, loaded, chat_error=None):
        self.loaded, self.chat_error, self.chats = loaded, chat_error, 0

    def models(self):
        return [{"id": m, "loaded": True} for m in self.loaded]

    def chat(self, *a, **kw):
        self.chats += 1
        if self.chat_error:
            raise self.chat_error
        return {}


def run_serving_check(fake):
    """Run the engine layer against the fake. The other engine checks crash on
    it and record fails; only the serving check's result is returned. The
    profile check's subprocess is stubbed so nothing reaches the real oMLX."""
    d = doctor.Doctor(quick=True)
    real_omlx, real_run = doctor.Omlx, doctor.subprocess.run
    doctor.Omlx = lambda: fake
    doctor.subprocess.run = lambda *a, **kw: SimpleNamespace(stdout="")
    try:
        with redirect_stdout(io.StringIO()):
            doctor.check_engine_omlx(d)
    finally:
        doctor.Omlx, doctor.subprocess.run = real_omlx, real_run
    return next(r for r in d.results if r.name == "8-bit served by the shipped engine")


class SkipTest(unittest.TestCase):
    def test_skip_counts_as_pass(self):
        d = doctor.Doctor()

        def busy():
            raise doctor.Skip("busy")
        with redirect_stdout(io.StringIO()):
            d.check("engine", "x", "behaviour", busy)
        r = d.results[0]
        self.assertTrue(r.ok)
        self.assertTrue(r.skipped)
        self.assertEqual(r.detail, "busy")

    def test_crash_is_still_a_fail(self):
        d = doctor.Doctor()
        with redirect_stdout(io.StringIO()):
            d.check("engine", "x", "behaviour", lambda: 1 / 0)
        self.assertFalse(d.results[0].ok)
        self.assertFalse(d.results[0].skipped)


class FlashNextTest(unittest.TestCase):
    FN = "Qwen3.8-Flash-Next-oQ4e-mtp"

    def test_skips_without_probing_while_flash_next_resident(self):
        fake = FakeOmlx([self.FN])
        r = run_serving_check(fake)
        self.assertTrue(r.skipped, r.detail)
        self.assertEqual(fake.chats, 0)        # did not try to load the 8-bit

    def test_507_after_flash_next_loaded_meanwhile_skips(self):
        fake = FakeOmlx([], OmlxError("POST /v1/chat/completions -> 507: ceiling"))
        real_models = fake.models
        fake.models = lambda: (fake.loaded.append(self.FN) if fake.chats else None,
                               real_models())[1]
        r = run_serving_check(fake)
        self.assertTrue(r.skipped, r.detail)

    def test_507_without_flash_next_fails(self):
        fake = FakeOmlx([], OmlxError("POST /v1/chat/completions -> 507: ceiling"))
        r = run_serving_check(fake)
        self.assertFalse(r.ok)
        self.assertFalse(r.skipped)


if __name__ == "__main__":
    unittest.main()
