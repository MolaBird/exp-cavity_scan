"""Live signal with simulated instruments and a throwaway datman store."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import datman as dm
import numpy as np

from instruments.lockin import LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from live_signal import live_signal
from storage import read_table


class LiveSignalTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()
        _, self.lockin, _ = simulated_instruments(VirtualSetup(time_scale=0.05))
        self.lockin.configure(LockInSettings())

    def test_trace_statistics_and_saving(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            trace = live_signal(self.lockin, duration_s=0.5, average_time_s=0.1)
        self.assertGreater(len(trace.readings), 10)
        every = trace.stats()
        part = trace.stats(0.1, 0.3)
        self.assertLess(part["count"], every["count"])
        self.assertAlmostEqual(every["mean"], np.mean([r.r for r in trace.readings]))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            entry = trace.save(sample="chip A/3", start_s=0.1, stop_s=0.3, store=self.store)
        self.assertIn(entry.id, printed.getvalue())
        self.assertEqual(len(read_table(entry, "signal.csv")), len(trace.readings))
        self.assertEqual(entry.meta["selection"]["count"], part["count"])
        self.assertEqual((entry.tags, entry.priority), (("live-signal", "simulated"), -1))
        self.assertIsNotNone(entry.preview)
        with self.assertRaises(ValueError):
            trace.stats(100, 200)


if __name__ == "__main__":
    unittest.main()
