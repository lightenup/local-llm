"""Tests for bench/memory_watch.py.

- vm_stat, swapusage and ps parsing
- rates skip reboots, long gaps and counter resets
- summary groups by wired limit, computes fit_limit, finds refusals in range
- --lineup drops other loaded sets; --workhours splits weekday 08-18
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import memory_watch as mw  # noqa: E402

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                  65536.
Pages inactive:                              65536.
Pages wired down:                           131072.
Pages occupied by compressor:                 65536.
"Translation faults":                     1652280458.
Swapins:                                        1244.
"""


def sample(ts, limit=0, boot="b1", swapins=0, free=65536, used=10.0, loaded=("m",)):
    return {"ts": ts, "boot": boot, "wired_limit_mb": limit,
            "memorystatus_level": 50, "swap_used_gib": 0.0,
            "vm": {"page_size": 16384, "free": free, "swapins": swapins},
            "omlx": {"used_gib": used, "max_gib": 91.2, "loaded": list(loaded)},
            "top": []}


class ParseTests(unittest.TestCase):

    def test_vm_stat(self):
        vm = mw.parse_vm_stat(VM_STAT)
        self.assertEqual(vm["page_size"], 16384)
        self.assertEqual(vm["wired"], 131072)
        self.assertEqual(vm["swapins"], 1244)
        self.assertNotIn("Translation faults", vm)
        self.assertEqual(mw.gib(vm, "wired"), 2.0)

    def test_swap(self):
        self.assertAlmostEqual(mw.parse_swap(
            "vm.swapusage: total = 1024.00M  used = 512.00M  free = 512.00M"), 0.5)
        self.assertEqual(mw.parse_swap("vm.swapusage: total = 2.00G  used = 1.50G"), 1.5)
        self.assertIsNone(mw.parse_swap(""))

    def test_ps(self):
        top = mw.parse_ps("1048576 /Applications/Zed.app/Contents/MacOS/zed\n 2048 claude\n", n=1)
        self.assertEqual(top, [{"name": "zed", "rss_gib": 1.0}])


class SummaryTests(unittest.TestCase):

    def test_rates_skip_reboot_gap_and_reset(self):
        ss = [sample("2026-11-24T10:00:00+01:00", swapins=0),
              sample("2026-11-24T10:00:30+01:00", swapins=10),   # 20/min
              sample("2026-11-24T10:10:30+01:00", swapins=20),   # gap > 5 min
              sample("2026-11-24T10:11:00+01:00", swapins=5),    # reset
              sample("2026-11-24T10:11:30+01:00", boot="b2", swapins=0)]
        self.assertEqual(mw.rates(ss)["swapins"], [20.0])

    def test_phases_fit_and_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "server.log").write_text(
                "2026-11-24 10:00:10,1 - x - projected memory 124GB would exceed the metal_cap memory ceiling\n"
                "2026-11-24 12:00:10,1 - x - would exceed the metal_cap\n")
            s = mw.summarise([sample("2026-11-24T10:00:00+01:00"),
                              sample("2026-11-24T10:00:30+01:00"),
                              sample("2026-11-24T11:00:00+01:00", limit=114688)],
                             margin=8.0, logs=Path(d))
        base = s["phases"]["0"]
        self.assertEqual(base["samples"], 2)
        self.assertEqual(base["refusals"], 1)
        # available 1 GiB free + oMLX 10 GiB - 8 GiB margin
        self.assertEqual(base["fit_limit_gib"]["min"], 3.0)
        self.assertEqual(s["phases"]["114688"]["refusals"], 0)
        self.assertIn("114688 MB", mw.render(s))
        # ceiling 91.2 - (used 10 + available 1)
        self.assertEqual(base["ceiling_gap_gib"]["p50"], 80.2)

    def test_lineup_and_workhours(self):
        ss = [sample("2026-11-25T09:00:00+01:00"),                  # Wednesday, work
              sample("2026-11-25T20:00:00+01:00"),                  # Wednesday, off
              sample("2026-11-28T10:00:00+01:00"),                  # Saturday, off
              sample("2026-11-25T10:00:00+01:00", loaded=("m", "x"))]
        s = mw.summarise(ss, margin=8.0, logs=Path("/nonexistent"),
                         lineup={"m"}, workhours=True)
        self.assertEqual(s["phases"]["0/work"]["samples"], 1)
        self.assertEqual(s["phases"]["0/off"]["samples"], 2)
        self.assertIn("default (0), work", mw.render(s))


if __name__ == "__main__":
    unittest.main()
