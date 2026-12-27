"""Dither of chip z: the waveform, the speed test, and the fringes it averages away."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import datman as dm
import numpy as np

from fringes import DITHER_UM, Z_STAGE, dither_speed_test, height_scan
from instruments.lockin import LockInSettings
from instruments.simulated import SimulatedStage, VirtualSetup, simulated_instruments
from instruments.stage import Position, dither_values, plan_dither
from manual_scan import ManualScan, ManualSettings
from storage import read_table


class DitherTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()
        self.setup = VirtualSetup(time_scale=0.0, position=VirtualSetup().optimum, noise_v=2e-6)
        self.setup.stray_v = (0.05 / 2) ** 2 * self.setup.signal()  # fringes of 5%
        self.stage, self.lockin, _ = simulated_instruments(self.setup)
        self.lockin.configure(LockInSettings())
        patcher = mock.patch("fringes.display")  # no figures in the test output
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_waveform(self) -> None:
        dither = plan_dither("x", 9.0, 0.57, 19.0, 1, Position(20, 20, 20))
        self.assertEqual(dither.samples, 53)
        self.assertAlmostEqual(dither.frequency_hz, 1000 / 53)
        values = dither_values(dither)
        self.assertEqual(values[0], 9.0)
        self.assertAlmostEqual(max(values), 9.57, places=3)
        with self.assertRaises(ValueError):
            plan_dither("x", 0.3, 0.57, 19.0, 1, Position(20, 20, 20))  # below 0
        with self.assertRaises(ValueError):
            plan_dither("x", 9.0, 0.57, 0.1, 1, Position(20, 20, 20))  # more than 8000 samples

    def test_a_move_stops_it(self) -> None:
        self.stage.start_dither(Z_STAGE, 0.5, 19.0)
        self.stage.move_to(self.stage.position)
        self.assertIsNone(self.stage.dither)
        self.assertIsNone(self.setup.dither)

    def test_speed_test(self) -> None:
        start = self.stage.position
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            tests = dither_speed_test(self.stage, duration_s=2.0)
        for test in tests:
            made = 1 / np.hypot(1, test.frequency_hz / self.setup.dither_bandwidth_hz)
            self.assertAlmostEqual(test.spread_um / DITHER_UM, made, delta=0.02)
            self.assertAlmostEqual(test.fit_hz, test.frequency_hz, delta=0.01 * test.frequency_hz)
        self.assertIn("no loss seen", printed.getvalue())
        self.assertEqual(self.stage.position, start)
        self.assertIsNone(self.stage.dither)

    def test_speed_test_finds_a_slow_stage(self) -> None:
        self.setup.dither_bandwidth_hz = 30.0
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            dither_speed_test(self.stage, duration_s=2.0)
        self.assertIn("falls behind", printed.getvalue())

    def test_speed_test_stops_if_not_in_um(self) -> None:
        class PercentStage(SimulatedStage):  # a controller that takes the waveform in % of the travel
            def record(self, axis, duration_s, *, poll_ms=10):
                times, values = super().record(axis, duration_s, poll_ms=poll_ms)
                return times, [v * 0.2 if self.dither else v for v in values]

        stage = PercentStage(self.setup)
        start = stage.position
        with self.assertRaisesRegex(RuntimeError, "not taken in um"), contextlib.redirect_stdout(io.StringIO()):
            dither_speed_test(stage, duration_s=1.0)
        self.assertIsNone(stage.dither)
        self.assertEqual(stage.position, start)

    def test_height_scan_with_dither(self) -> None:
        start = self.stage.position
        with contextlib.redirect_stdout(io.StringIO()):
            plain = height_scan(self.lockin, self.stage, sample="chip A/3", store=self.store)
            shaken = height_scan(self.lockin, self.stage, sample="chip A/3", dither_um=DITHER_UM, store=self.store)
        self.assertAlmostEqual(plain.fit["amplitude"], 0.05, places=2)
        self.assertLess(shaken.fit["amplitude"], 0.003)
        self.assertIn("dither", shaken.entry.tags)
        self.assertAlmostEqual(shaken.entry.meta["dither"]["amplitude_um"], DITHER_UM)
        self.assertEqual(self.stage.position, start)
        self.assertIsNone(self.stage.dither)

    def test_manual_scan_with_dither(self) -> None:
        frequencies = np.linspace(195, 195.012, 16)  # 2.5 fringes
        resonance = 1 / (1 + (2e3 * (frequencies - 195) / 5) ** 2) + 0.1
        flatness = {}
        for dither_um in (0.0, DITHER_UM):
            settings = ManualSettings(sample="chip A/3", dither_um=dither_um)
            manual = ManualScan(self.lockin, self.stage, settings, store=self.store, show=False)
            for frequency in frequencies:
                self.setup.frequency_thz = frequency
                manual.read_point()
                if dither_um and len(manual.points) == 8:
                    self.stage.move_to(self.stage.position)  # an alignment in between stops it
            with contextlib.redirect_stdout(io.StringIO()):
                entry = manual.finish()
            relative = read_table(entry)["r"] / resonance
            flatness[dither_um] = relative.std() / relative.mean()
            self.assertIsNone(self.stage.dither)
        self.assertGreater(flatness[0.0], 0.02)
        self.assertLess(flatness[DITHER_UM], 0.002)
        self.assertAlmostEqual(entry.meta["dither"]["amplitude_um"], DITHER_UM)

    def test_settings(self) -> None:
        with self.assertRaises(ValueError):
            ManualSettings(sample="chip A/3", dither_um=0.57, height_step_um=0.75)
        with self.assertRaises(ValueError):
            ManualScan(self.lockin, None, ManualSettings(sample="chip A/3", dither_um=0.57), store=self.store, show=False)


if __name__ == "__main__":
    unittest.main()
