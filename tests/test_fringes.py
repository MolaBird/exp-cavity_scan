"""Fringes of a simulated stray beam: their contrast, and the 1:2:1 average over three heights."""

import contextlib
import io
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import datman as dm
import numpy as np

from fringes import HEIGHT_STEP_UM, ThreeHeightScan, combine, compare_fringes, fit_contrast, resume_or_start_heights
from instruments.lockin import LockInSettings, Reading
from instruments.simulated import SimulatedStage, VirtualSetup, simulated_instruments
from instruments.stage import Position
from manual_scan import ManualScan, ManualSettings
from storage import read_table

PERIOD_UM, PATH_CM = 1.49, 6.25
OFF_TARGET = (0.0186, -0.0067, 0.0079)  # what the real stage reads beside the target it holds
SETTINGS = ManualSettings(sample="chip A/3")


@dataclass
class StraySetup(VirtualSetup):
    """The virtual setup with a stray beam that misses the chip."""

    contrast: float = 0.1
    wavenumber: float = 0.0  # 1/cm, from an arbitrary zero

    def signal(self) -> float:
        cycles = self.wavenumber * PATH_CM + self.position.x / PERIOD_UM
        return super().signal() * (1 + self.contrast * np.cos(2 * np.pi * cycles))


class OffTargetStage(SimulatedStage):
    @property
    def position(self) -> Position:
        return Position(*np.add(self._setup.position, OFF_TARGET))


class FringesTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()
        self.setup = StraySetup(time_scale=0.0, position=VirtualSetup().optimum, noise_v=2e-6)
        self.stage, self.lockin, _ = simulated_instruments(self.setup)
        self.lockin.configure(LockInSettings())

    def scan(self, kind: type[ManualScan], points: int = 26) -> ManualScan:
        """55 to 60 mA, with the current that the simulated knob does not have."""
        scan = kind(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        for current in np.linspace(55, 60, points):
            self.setup.wavenumber = -0.13573 * (current - 80) - 0.000413 * (current - 80) ** 2
            read = lambda: (self.lockin.read(1.0), np.array([current / -100]))  # noqa: B023, E731
            with mock.patch.object(scan, "_simulated_read", read):
                scan.read_point()
        with contextlib.redirect_stdout(io.StringIO()):
            scan.finish()
        return scan

    def test_weights(self) -> None:
        readings = [Reading(x, 0.0, 0.1, 600.0, False) for x in (1.0, 2.0, 5.0)]
        self.assertAlmostEqual(combine(readings).x, 2.5)

    def test_contrast_of_a_plain_scan(self) -> None:
        table = read_table(self.scan(ManualScan).entry)
        fit = fit_contrast(table["current_ma"], table["r"], (55, 60))
        self.assertAlmostEqual(fit.contrast, 0.1, places=2)
        self.assertAlmostEqual(fit.path_cm, PATH_CM, places=1)
        self.assertAlmostEqual(fit.stray / fit.signal, 0.05**2, places=4)
        with self.assertRaises(ValueError):
            fit_contrast(table["current_ma"], table["r"], (20, 30))

    def test_three_heights_cancel_the_fringes(self) -> None:
        start = self.stage.position
        scan = self.scan(ThreeHeightScan)
        self.assertEqual(self.stage.position, start)
        with contextlib.redirect_stdout(io.StringIO()) as printed, mock.patch("fringes.display"):
            middle, average = compare_fringes([None, scan]).values()
        self.assertAlmostEqual(middle.contrast, 0.1, places=2)
        self.assertLess(average.contrast, 0.005)
        self.assertIn("middle height", printed.getvalue())
        self.assertEqual(scan.entry.meta["scan"]["height_step_um"], HEIGHT_STEP_UM)
        self.assertEqual(len(scan.plot.middle), len(scan.points))

    def test_stage_does_not_walk_away(self) -> None:
        self.stage = OffTargetStage(self.setup)
        center = self.stage.position
        scan = self.scan(ThreeHeightScan, points=20)
        np.testing.assert_allclose(self.setup.position, center)
        self.assertEqual(len({point.stage_z_um for point in scan.points}), 1)

    def test_a_failed_way_back_keeps_the_center(self) -> None:
        scan = ThreeHeightScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        scan.read_point()
        center, move_to = scan.center, self.stage.move_to

        def stuck(target: Position) -> None:
            if target == center and self.stage.position != center._replace(x=center.x - HEIGHT_STEP_UM):
                raise TimeoutError("did not settle")
            move_to(target)

        with mock.patch.object(self.stage, "move_to", stuck), self.assertRaises(TimeoutError):
            scan.read_point()
        self.assertNotEqual(self.stage.position, center)
        scan.read_point()
        self.assertEqual((scan.center, self.stage.position), (center, center))

    def test_alignment_during_a_scan_is_kept(self) -> None:
        scan = ThreeHeightScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        scan.read_point()
        aligned = self.stage.position._replace(y=9.5)
        self.stage.move_to(aligned)
        scan.read_point()
        self.assertEqual(self.stage.position, aligned)

    def test_rerunning_the_cell_continues(self) -> None:
        scan = ThreeHeightScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        scan.read_point()
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("manual_scan.display"):
            self.assertIs(resume_or_start_heights(scan, self.lockin, self.stage, SETTINGS), scan)

    def test_needs_stage_and_lockin(self) -> None:
        with self.assertRaises(ValueError):
            ThreeHeightScan(self.lockin, None, SETTINGS, store=self.store, show=False)
        without_lockin = ManualSettings(sample="chip A/3", use_lockin=False)
        with self.assertRaises(ValueError):
            ThreeHeightScan(self.lockin, self.stage, without_lockin, store=self.store, show=False)


if __name__ == "__main__":
    unittest.main()
