"""Fringes of a simulated stray beam, and the 1:2:1 average over three heights that cancels them."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import datman as dm
import numpy as np

from fringes import HEIGHT_STEP_UM, PERIOD_UM, combine, fit_fringes, height_scan
from instruments.lockin import LockInSettings, Reading
from instruments.simulated import SimulatedStage, VirtualSetup, simulated_instruments
from instruments.stage import Position
from manual_scan import ManualScan, ManualSettings
from storage import read_table


class FringesTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()
        self.setup = VirtualSetup(time_scale=0.0, position=VirtualSetup().optimum, noise_v=2e-6)
        self.setup.stray_v = (0.05 / 2) ** 2 * self.setup.signal()  # fringes of 5%
        self.stage, self.lockin, _ = simulated_instruments(self.setup)
        self.lockin.configure(LockInSettings())

    def test_weights(self) -> None:
        readings = [Reading(x, 0.0, 0.1, 600.0, False) for x in (1.0, 2.0, 5.0)]
        self.assertAlmostEqual(combine(readings).x, 2.5)

    def test_fit_finds_period_and_amplitude(self) -> None:
        z = np.linspace(-2, 2, 41)
        fit = fit_fringes(z, 100 * (1 + 0.01 * z + 0.03 * np.cos(2 * np.pi * z / 1.6 + 1)))
        self.assertAlmostEqual(fit["period_um"], 1.6, places=2)
        self.assertAlmostEqual(fit["amplitude"], 0.03, places=3)

    def test_height_scan(self) -> None:
        start = self.stage.position
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            scan = height_scan(self.lockin, self.stage, sample="chip A/3", store=self.store)
        self.assertEqual(self.stage.position, start)
        self.assertAlmostEqual(scan.fit["period_um"], PERIOD_UM, places=1)
        self.assertAlmostEqual(scan.fit["amplitude"], 0.05, places=2)
        self.assertLess(scan.fit_combined["amplitude"], 0.005)
        self.assertIn(scan.entry.id, printed.getvalue())
        self.assertEqual(len(read_table(scan.entry, "height_scan.csv")), 31)
        self.assertEqual(scan.entry.tags, ("fringes", "height-scan", "simulated"))

    def test_manual_scan_at_three_heights(self) -> None:
        settings = ManualSettings(sample="chip A/3", height_step_um=HEIGHT_STEP_UM)
        manual = ManualScan(self.lockin, self.stage, settings, store=self.store, show=False)
        start = self.stage.position
        for frequency in np.linspace(195, 195.012, 16):  # 2.5 fringes
            self.setup.frequency_thz = frequency
            manual.read_point()
        self.assertEqual(self.stage.position, start)
        with contextlib.redirect_stdout(io.StringIO()):
            table = read_table(manual.finish())
        resonance = 1 / (1 + (2e3 * (np.linspace(195, 195.012, 16) - 195) / 5) ** 2) + 0.1
        alone, cured = (table[key] / resonance for key in ("r_center", "r"))
        self.assertGreater(alone.std() / alone.mean(), 0.02)
        self.assertLess(cured.std() / cured.mean(), 0.003)

    def test_stage_does_not_walk_away(self) -> None:
        """The real stage reads a few nm off the target it holds; returning to a fresh reading after every
        point would walk it away by that much per point."""

        class OffsetStage(SimulatedStage):
            @property
            def position(self) -> Position:
                return Position(*(a + b for a, b in zip(self._setup.position, (0.0186, -0.0067, 0.0079))))

        stage = OffsetStage(self.setup)
        start = self.setup.position  # the target the stage holds
        settings = ManualSettings(sample="chip A/3", height_step_um=0.75)
        manual = ManualScan(self.lockin, stage, settings, store=self.store, show=False)
        for _ in range(20):
            manual.read_point()
        np.testing.assert_allclose(self.setup.position, Position(*(a + b for a, b in zip(start, (0.0186, -0.0067, 0.0079)))))
        heights = {point.stage_z_um for point in manual.points}
        self.assertEqual(len(heights), 1)  # the middle height is the same for every point

    def test_needs_stage_and_lockin(self) -> None:
        settings = ManualSettings(sample="chip A/3", height_step_um=HEIGHT_STEP_UM)
        with self.assertRaises(ValueError):
            ManualScan(self.lockin, None, settings, store=self.store, show=False)
        with self.assertRaises(ValueError):
            ManualSettings(sample="chip A/3", height_step_um=HEIGHT_STEP_UM, use_lockin=False)


if __name__ == "__main__":
    unittest.main()
