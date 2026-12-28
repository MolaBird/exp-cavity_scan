"""The dither of chip z: its plan, the calls to the controller, and simulated scans with a stray beam."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import datman as dm
import numpy as np

import dither
from dither import (
    DITHER_UM,
    DitherScan,
    check_dither,
    dithering,
    plan_dither,
    playing,
    resume_or_start_dither,
    start_dither,
    stop_dither,
    whole_periods,
    z_scan,
)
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
        self.volts = 62.0

    def GetMaxOutputVoltage(self) -> float:  # noqa: N802
        return 75.0

    def GetOutputVoltage(self) -> float:  # noqa: N802
        return self.volts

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
        self._channels[0].calls.append("move")
        self.moves.append(target)
        self.position = target

    def close(self) -> None:
        self._channels[0].calls.append("close")


class ShakenStage(FakeStage):
    """Reports a sine read at random moments, smoothed as the controller smooths it (15% at 18 Hz)."""

    def __init__(self) -> None:
        self._channels = [FakeChannel(), FakeChannel(), FakeChannel()]
        self.moves: list[Position] = []
        self._phases = iter(np.random.default_rng(1).uniform(0, 2 * np.pi, 5000))
        self.reported_um = DITHER_UM / np.hypot(1, 2 * np.pi * plan_dither(9.38).frequency_hz * dither.READOUT_LAG_S)

    @property
    def position(self) -> Position:
        return Position(9.38 + self.reported_um * np.sin(next(self._phases)), 9.75, 9.89)


def fake_kinesis() -> SimpleNamespace:
    parameters = type("LUTWaveParameters", (SimpleNamespace,), {"PiezoOutputLUTModes": SimpleNamespace(Continuous="continuous")})
    return SimpleNamespace(Decimal=float, Int16=int, UInt32=int, LUTWaveParameters=parameters)


class PlanTest(unittest.TestCase):
    def test_the_sine_asked_is_the_motion_wanted(self) -> None:
        plan = plan_dither(9.38, DITHER_UM, 18.0)
        self.assertEqual(plan.values, 53)
        self.assertAlmostEqual(plan.frequency_hz, 17.97, places=2)
        self.assertAlmostEqual(DITHER_UM, 0.570, places=3)
        self.assertAlmostEqual(np.ptp(dither.waveform(plan)) / 2, DITHER_UM, places=3)
        self.assertAlmostEqual(dither.waveform(plan)[0], 9.38)

    def test_rejects_what_does_not_fit(self) -> None:
        for arguments in ((0.3, DITHER_UM, 18.0), (9.38, DITHER_UM, 40.0), (9.38, 0.0, 18.0), (19.8, DITHER_UM, 18.0)):
            with self.assertRaises(ValueError):
                plan_dither(*arguments)
        plan_dither(1.0, DITHER_UM, 18.0)

    def test_whole_periods(self) -> None:
        plan = plan_dither(9.38, DITHER_UM, 2.0)
        self.assertAlmostEqual(whole_periods(1.0, plan), 2 * plan.period_s)
        self.assertAlmostEqual(whole_periods(1.3, plan), 3 * plan.period_s)
        self.assertAlmostEqual(whole_periods(0.1, plan), plan.period_s)


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stage = FakeStage()
        self.channel = self.stage._channels[0]  # stage x moves chip z
        for patch in (mock.patch("dither._kinesis", fake_kinesis), mock.patch("dither.time.sleep")):
            patch.start()
            self.addCleanup(patch.stop)

    def test_plays_the_sine_and_stops(self) -> None:
        with dithering(self.stage) as plan:
            self.assertEqual(self.channel.calls, ["start"])
            self.assertIs(playing(self.stage), plan)
        self.assertEqual(self.channel.calls, ["start", "stop"])
        self.assertIsNone(playing(self.stage))
        volts = np.array([self.channel.table[k] for k in range(plan.values)])
        np.testing.assert_allclose(volts, dither.waveform(plan) * 75 / 20)
        self.assertAlmostEqual(volts.max() * 20 / 75 - 9.38, DITHER_UM, places=3)
        self.assertEqual((self.channel.parameters.CycleLength, self.channel.parameters.LUTValDelay), (53, 1))
        self.assertEqual(self.channel.parameters.Mode, "continuous")
        self.assertEqual(self.stage.moves, [])  # the controller returns to the held position by itself
        self.assertEqual(self.stage._channels[1].calls, [])

    def test_stops_after_an_error(self) -> None:
        with self.assertRaises(RuntimeError), dithering(self.stage):
            raise RuntimeError("the reading failed")
        self.assertEqual(self.channel.calls, ["start", "stop"])

    def test_a_move_stops_the_sine_first(self) -> None:
        start_dither(self.stage)
        target = self.stage.position._replace(y=10.0)
        self.stage.move_to(target)
        self.assertEqual(self.channel.calls, ["start", "stop", "move"])
        self.assertEqual(self.stage.position, target)
        self.assertIsNone(playing(self.stage))
        self.stage.move_to(target)  # the stage is as it was before the sine
        self.assertEqual(self.channel.calls, ["start", "stop", "move", "move"])

    def test_closing_stops_the_sine_first(self) -> None:
        start_dither(self.stage)
        self.stage.close()
        self.assertEqual(self.channel.calls, ["start", "stop", "close"])

    def test_starting_again_stops_the_first(self) -> None:
        start_dither(self.stage)
        start_dither(self.stage, DITHER_UM / 2)
        self.assertEqual(self.channel.calls, ["start", "stop", "start"])
        self.assertAlmostEqual(playing(self.stage).amplitude_um, DITHER_UM / 2)

    def test_stop_reaches_a_sine_left_by_another_session(self) -> None:
        stop_dither(self.stage)
        self.assertEqual(self.channel.calls, ["stop"])

    def test_moves_back_if_the_controller_does_not(self) -> None:
        held = self.stage.position
        with mock.patch("dither.time.monotonic", side_effect=[0.0, 10.0]), dithering(self.stage):
            self.stage.position = held._replace(x=held.x + 0.4)
        self.assertEqual(self.stage.moves, [held])

    def test_does_not_start_what_does_not_fit(self) -> None:
        self.stage.position = Position(0.3, 9.75, 9.89)
        with self.assertRaises(ValueError), dithering(self.stage):
            pass
        self.assertEqual(self.channel.calls, [])

    def test_keeps_the_top_of_the_sine_below_the_voltage_limit(self) -> None:
        self.channel.volts = 73.0  # + 6 V/um x 0.57 um is above 75 V
        with self.assertRaisesRegex(ValueError, "76 V"):
            start_dither(self.stage)
        self.assertNotIn("start", self.channel.calls)
        self.assertIsNone(playing(self.stage))

    def test_check_undoes_the_smoothing_of_the_reported_position(self) -> None:
        clock = iter(np.arange(0, 1000, 0.02))
        with (
            mock.patch("dither.time.monotonic", lambda: next(clock)),
            mock.patch("dither._settle"),
            contextlib.redirect_stdout(io.StringIO()) as printed,
        ):
            ratio = check_dither(ShakenStage(), seconds=20.0)
        self.assertAlmostEqual(ratio, 1.0, delta=0.05)
        self.assertIn("15% of the motion", printed.getvalue())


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
        meta = scan.entry.meta
        self.assertAlmostEqual(meta["scan"]["dither"]["amplitude_um"], DITHER_UM)
        self.assertAlmostEqual(meta["scan"]["average_time_s"], 18 * scan.dither.period_s)
        self.assertEqual(meta["stage_position_um"], start._asdict())
        self.assertEqual(len(read_table(scan.entry)), 26)

    def test_half_the_amplitude_leaves_fringes(self) -> None:
        self.assertGreater(self.contrast(self.scan(DitherScan, amplitude_um=DITHER_UM / 2)), 0.05)

    def test_the_sine_runs_from_the_first_point_until_finish(self) -> None:
        scan = DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        self.assertIsNone(playing(self.stage))
        scan.read_point()
        first = playing(self.stage)
        self.assertIsNotNone(first)
        scan.read_point()
        self.assertIs(playing(self.stage), first)
        with contextlib.redirect_stdout(io.StringIO()):
            scan.finish()
        self.assertIsNone(playing(self.stage))

    def test_an_alignment_in_between_restarts_the_sine_there(self) -> None:
        scan = DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        scan.read_point()
        aligned = self.stage.position._replace(x=self.stage.position.x + 0.4, y=self.stage.position.y - 0.2)
        self.stage.move_to(aligned)
        self.assertIsNone(playing(self.stage))
        self.assertEqual(self.stage.position, aligned)
        scan.read_point()
        self.assertAlmostEqual(scan.dither.center_um, aligned.x)
        self.assertEqual(self.stage.position, aligned)

    def test_a_new_scan_stops_the_sine_of_one_left_open(self) -> None:
        DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False).read_point()
        self.assertIsNotNone(playing(self.stage))
        DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        self.assertIsNone(playing(self.stage))

    def test_rerunning_the_cell_continues(self) -> None:
        scan = DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)
        scan.read_point()
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("manual_scan.display"):
            self.assertIs(resume_or_start_dither(scan, self.lockin, self.stage, SETTINGS), scan)
        self.assertIsNotNone(playing(self.stage))

    def test_needs_stage_lockin_and_room(self) -> None:
        without_lockin = ManualSettings(sample="chip A/3", use_lockin=False)
        for stage, settings in ((None, SETTINGS), (self.stage, without_lockin)):
            with self.assertRaises(ValueError):
                DitherScan(self.lockin, stage, settings, store=self.store, show=False)
        self.stage.move_to(self.stage.position._replace(x=0.3))
        with self.assertRaises(ValueError):
            DitherScan(self.lockin, self.stage, SETTINGS, store=self.store, show=False)

    def test_scan_along_z(self) -> None:
        start = self.stage.position
        with contextlib.redirect_stdout(io.StringIO()) as printed, mock.patch("plotting.display"):
            scan = z_scan(self.lockin, self.stage, sample="chip A/3", store=self.store)
        self.assertEqual(self.stage.position, start)
        self.assertIsNone(playing(self.stage))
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

    def test_scan_along_z_tells_a_stage_that_does_not_follow(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as printed, mock.patch("plotting.display"):
            z_scan(self.lockin, self.stage, sample="chip A/3", amplitude_um=DITHER_UM / 7, store=self.store)
        self.assertIn("hardly changes the fringes", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
