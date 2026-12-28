"""The dither of chip z: its plan, the calls to the controller, and simulated scans with a stray beam."""

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import datman as dm
import numpy as np

import dither
from dither import DITHER_UM, LAG_S, DitherScan, dithering, plan_dither, resume_or_start_dither, whole_periods, z_scan
from fringes import compare_fringes
from instruments.lockin import LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from instruments.stage import Position
from manual_scan import ManualScan, ManualSettings
from storage import read_table
from tests.test_fringes import PERIOD_UM, StraySetup

SETTINGS = ManualSettings(sample="chip A/3")


class FakeChannel:
    """Stands in for a Kinesis channel: keeps what it is told."""

    def __init__(self) -> None:
        self.table: dict[int, float] = {}
        self.calls: list[str] = []
        self.parameters = None

    def GetMaxOutputVoltage(self) -> float:  # noqa: N802
        return 75.0

    def SetLUTwaveSample(self, index: int, volts: float) -> None:  # noqa: N802
        self.table[index] = volts

    def SetLUTwaveParams(self, parameters: SimpleNamespace) -> None:  # noqa: N802
        self.parameters = parameters

    def StartLUTwave(self) -> None:  # noqa: N802
        self.calls.append("start")

    def StopLUTwave(self) -> None:  # noqa: N802
        self.calls.append("stop")


class FakeStage:
    """A stage that is not simulated, as far as the dither uses it."""

    travel = Position(20.0, 20.0, 20.0)

    def __init__(self) -> None:
        self.position = Position(9.38, 9.75, 9.89)
        self._channels = [FakeChannel(), FakeChannel(), FakeChannel()]
        self.moves: list[Position] = []

    def describe(self) -> dict:
        return {"simulated": False}

    def move_to(self, target: Position) -> None:
        self.moves.append(target)
        self.position = target


def fake_kinesis() -> SimpleNamespace:
    parameters = type("LUTWaveParameters", (SimpleNamespace,), {"PiezoOutputLUTModes": SimpleNamespace(Continuous="continuous")})
    return SimpleNamespace(Decimal=float, Int16=int, UInt32=int, LUTWaveParameters=parameters)


class PlanTest(unittest.TestCase):
    def test_demand_makes_up_for_the_lag(self) -> None:
        plan = plan_dither(9.38, DITHER_UM, 18.0)
        self.assertEqual(plan.values, 53)
        self.assertAlmostEqual(plan.frequency_hz, 17.97, places=2)
        self.assertAlmostEqual(plan.demand_um, DITHER_UM * math.hypot(1, 2 * math.pi * plan.frequency_hz * LAG_S))
        self.assertAlmostEqual(plan.demand_um, 3.91, places=2)
        self.assertAlmostEqual(DITHER_UM, 0.570, places=3)

    def test_rejects_what_does_not_fit(self) -> None:
        for arguments in ((2.0, DITHER_UM, 18.0), (9.38, DITHER_UM, 40.0), (9.38, 0.0, 18.0), (17.0, DITHER_UM, 18.0)):
            with self.assertRaises(ValueError):
                plan_dither(*arguments)
        plan_dither(2.0, DITHER_UM, 2.0)  # at 2 Hz the sine asked for is small enough

    def test_whole_periods(self) -> None:
        plan = plan_dither(9.38, DITHER_UM, 2.0)
        self.assertAlmostEqual(whole_periods(1.0, plan), 2 * plan.period_s)
        self.assertAlmostEqual(whole_periods(1.3, plan), 3 * plan.period_s)
        self.assertAlmostEqual(whole_periods(0.1, plan), plan.period_s)


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stage = FakeStage()
        for patch in (mock.patch("dither._kinesis", fake_kinesis), mock.patch("dither.time.sleep")):
            patch.start()
            self.addCleanup(patch.stop)

    def test_plays_the_sine_and_stops(self) -> None:
        channel = self.stage._channels[0]  # stage x moves chip z
        with dithering(self.stage) as plan:
            self.assertEqual(channel.calls, ["start"])
        self.assertEqual(channel.calls, ["start", "stop"])
        volts = np.array([channel.table[k] for k in range(plan.values)])
        np.testing.assert_allclose(volts, dither.waveform(plan) * 75 / 20)
        self.assertAlmostEqual(volts.max() * 20 / 75 - 9.38, plan.demand_um, places=2)
        self.assertEqual((channel.parameters.CycleLength, channel.parameters.LUTValDelay), (53, 1))
        self.assertEqual(channel.parameters.Mode, "continuous")
        self.assertEqual(self.stage.moves, [])  # the controller returns to the held position by itself
        self.assertEqual(self.stage._channels[1].calls, [])

    def test_stops_after_an_error(self) -> None:
        with self.assertRaises(RuntimeError), dithering(self.stage):
            raise RuntimeError("the reading failed")
        self.assertEqual(self.stage._channels[0].calls, ["start", "stop"])

    def test_moves_back_if_the_controller_does_not(self) -> None:
        held = self.stage.position
        with mock.patch("dither.time.monotonic", side_effect=[0.0, 10.0]), dithering(self.stage):
            self.stage.position = held._replace(x=held.x + 0.4)
        self.assertEqual(self.stage.moves, [held])

    def test_does_not_start_what_does_not_fit(self) -> None:
        self.stage.position = Position(2.0, 9.75, 9.89)
        with self.assertRaises(ValueError), dithering(self.stage):
            pass
        self.assertEqual(self.stage._channels[0].calls, [])


class SimulatedScanTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()
        self.setup = StraySetup(time_scale=0.0, position=VirtualSetup().optimum, noise_v=2e-6)
        self.stage, self.lockin, _ = simulated_instruments(self.setup)
        self.lockin.configure(LockInSettings())

    def scan(self, make: type[ManualScan], **options: float) -> ManualScan:
        """55 to 60 mA, with the current that the simulated knob does not have."""
        scan = make(self.lockin, self.stage, SETTINGS, **options, store=self.store, show=False)
        for current in np.linspace(55, 60, 26):
            self.setup.wavenumber = -0.13573 * (current - 80) - 0.000413 * (current - 80) ** 2
            read = lambda: (self.lockin.read(1.0), np.array([current / -100]))  # noqa: B023, E731
            with mock.patch.object(scan, "_simulated_read", read):
                scan.read_point()
        with contextlib.redirect_stdout(io.StringIO()):
            scan.finish()
        return scan

    def contrast(self, scan: ManualScan) -> float:
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("fringes.display"):
            (fit,) = compare_fringes([scan]).values()
        return fit.contrast

    def test_the_dither_cancels_the_fringes(self) -> None:
        start = self.stage.position
        scan = self.scan(DitherScan)
        self.assertEqual(self.stage.position, start)
        self.assertLess(self.contrast(scan), 0.005)
        self.assertAlmostEqual(self.contrast(self.scan(ManualScan)), 0.1, places=2)
        meta = scan.entry.meta["scan"]
        self.assertAlmostEqual(meta["dither"]["amplitude_um"], DITHER_UM)
        self.assertAlmostEqual(meta["average_time_s"], 18 * scan.dither.period_s)
        self.assertEqual(len(read_table(scan.entry)), 26)

    def test_half_the_amplitude_leaves_fringes(self) -> None:
        self.assertGreater(self.contrast(self.scan(DitherScan, amplitude_um=DITHER_UM / 2)), 0.05)

    def test_rerunning_the_cell_continues(self) -> None:
        scan = DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        scan.read_point()
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("manual_scan.display"):
            self.assertIs(resume_or_start_dither(scan, self.lockin, self.stage, SETTINGS), scan)

    def test_needs_stage_lockin_and_room(self) -> None:
        without_lockin = ManualSettings(sample="chip A/3", use_lockin=False)
        for stage, settings in ((None, SETTINGS), (self.stage, without_lockin)):
            with self.assertRaises(ValueError):
                DitherScan(self.lockin, stage, settings, store=self.store, show=False)
        self.stage.move_to(self.stage.position._replace(x=2.0))
        with self.assertRaises(ValueError):
            DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)

    def test_scan_along_z(self) -> None:
        start = self.stage.position
        with contextlib.redirect_stdout(io.StringIO()) as printed, mock.patch("plotting.display"):
            scan = z_scan(self.lockin, self.stage, sample="chip A/3", store=self.store)
        self.assertEqual(self.stage.position, start)
        self.assertAlmostEqual(scan.fringes, 0.1, places=2)
        self.assertAlmostEqual(scan.period_um, PERIOD_UM, delta=0.03)
        self.assertLess(abs(scan.left), 0.005)
        self.assertNotIn("too", printed.getvalue())
        self.assertIn("dither", scan.entry.tags)
        table = read_table(scan.entry, "z_scan.csv")
        self.assertEqual(len(table), 25)
        self.assertIn("r_shaken", table.dtype.names)

    def test_scan_along_z_tells_a_wrong_amplitude(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as printed, mock.patch("plotting.display"):
            scan = z_scan(self.lockin, self.stage, sample="chip A/3", amplitude_um=1.1 * DITHER_UM, store=self.store)
        self.assertLess(scan.left, -0.005)  # past the zero the fringes come back upside down
        self.assertIn("too large", printed.getvalue())
        self.assertIn(f"amplitude_um={DITHER_UM:.2f}", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
