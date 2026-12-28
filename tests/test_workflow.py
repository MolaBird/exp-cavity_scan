"""Hardware-free checks. Run from the repository root: python -m unittest"""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import datman as dm
import numpy as np
from matplotlib.figure import Figure

from alignment import AlignmentSettings, align, chip_position
from instruments.lockin import SETTLING_99, LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from instruments.stage import RAMP_STEP_V, PiezoStage, Position, center
from scan import ScanSettings, run_scan
from storage import TABLE, read_table


def fast_setup(**changes: object) -> VirtualSetup:
    return replace(VirtualSetup(time_scale=0.0), **changes)


class LockInSettingsTest(unittest.TestCase):
    def test_settling_table_matches_filter_response(self) -> None:
        for order, t in enumerate(SETTLING_99, start=1):
            remaining = math.exp(-t) * sum(t**k / math.factorial(k) for k in range(order))
            self.assertAlmostEqual(remaining, 0.01, delta=2e-4)


class FakeChannel:
    """Records the commands that a BPC303 channel receives."""

    DeviceID = "71000001-1"

    def __init__(self, volts: float, zeroed: bool = True) -> None:
        self.volts, self.log = volts, []
        self.zeroed, self.zeroing_looks, self.position = zeroed, 0, 0.0

    @property
    def Status(self) -> SimpleNamespace:
        """The zeroing routine shows in two status reports, then the sensor is zeroed."""
        zeroing = self.zeroing_looks > 0
        self.zeroing_looks -= zeroing
        return SimpleNamespace(IsZeroing=zeroing, IsZeroed=self.zeroed and not zeroing)

    def SetZero(self) -> None:
        self.log.append("zero")
        self.zeroed, self.zeroing_looks = True, 2

    def GetOutputVoltage(self) -> float:
        return self.volts

    def SetOutputVoltage(self, volts: float) -> None:
        self.volts = volts
        self.log.append(volts)

    def SetPositionControlMode(self, mode: str) -> None:
        self.log.append(mode)

    def GetPosition(self) -> float:
        return self.position

    def SetPosition(self, position: float) -> None:
        self.position = position

    def GetMaxTravel(self) -> float:
        return 20.0

    def DisableDevice(self) -> None:
        self.log.append("off")

    def IsSettingsInitialized(self) -> bool:
        return True

    def StartPolling(self, _: int) -> None:
        pass

    EnableDevice = StopPolling = lambda self: None
    GetPiezoConfiguration = StartPolling


def fake_stage(*volts: float) -> PiezoStage:
    stage = object.__new__(PiezoStage)
    stage._api = SimpleNamespace(Decimal=float, OpenLoop="open loop")
    stage._channels = [FakeChannel(v) for v in volts]
    stage._device = SimpleNamespace(Disconnect=lambda _: None)
    return stage


class StageCloseTest(unittest.TestCase):
    def test_close_ramps_down_zeroes_the_sensors_and_switches_off(self) -> None:
        stage = fake_stage(73.0, 0.0, 30.0)
        channels = stage._channels
        stage.close()
        for channel, start in zip(channels, (73.0, 0.0, 30.0)):
            self.assertEqual(channel.log[0], "open loop")
            self.assertEqual(channel.log[-3:], [0.0, "zero", "off"])
            ramp = [start, *channel.log[1:-2]]
            self.assertTrue(all(0 <= a - b <= RAMP_STEP_V + 1e-9 for a, b in zip(ramp, ramp[1:])))
        self.assertEqual((stage._channels, stage._device), ([], None))

    def test_close_disconnects_even_if_a_voltage_stays(self) -> None:
        stage = fake_stage(50.0)
        channel = stage._channels[0]
        channel.SetOutputVoltage = lambda _: None  # the voltage stays at 50 V
        with self.assertRaises(RuntimeError):
            stage.close()
        self.assertEqual(channel.log[-2:], ["zero", "off"])
        self.assertEqual((stage._channels, stage._device), ([], None))

    def test_close_switches_off_even_if_the_zeroing_does_not_start(self) -> None:
        stage = fake_stage(50.0)
        channel = stage._channels[0]
        channel.SetZero = lambda: None
        with mock.patch("instruments.stage.ZERO_TIMEOUT_S", 0.1), self.assertRaises(TimeoutError):
            stage.close()
        self.assertEqual(channel.log[-2:], [0.0, "off"])
        self.assertEqual((stage._channels, stage._device), ([], None))


class StageOpenTest(unittest.TestCase):
    def open(self, zeroed: bool) -> list[FakeChannel]:
        """What the three channels are told when a stage is opened."""
        channels = [FakeChannel(0.0, zeroed) for _ in range(3)]
        device = SimpleNamespace(Connect=lambda _: None, GetChannel=lambda n: channels[n - 1], Disconnect=lambda _: None)
        api = SimpleNamespace(
            Decimal=float,
            OpenLoop="open loop",
            CloseLoop="closed loop",
            BenchtopPiezo=SimpleNamespace(CreateBenchtopPiezo=lambda _: device),
        )
        with (
            mock.patch("instruments.stage._load_kinesis", lambda _: api),
            mock.patch("instruments.stage._select_serial", lambda *_: "71000001"),
            mock.patch("instruments.stage.time.sleep"),
        ):
            PiezoStage()
        return channels

    def test_opening_zeroes_sensors_that_the_controller_has_forgotten(self) -> None:
        for channel in self.open(zeroed=False):
            self.assertEqual(channel.log, ["open loop", 0.0, "zero", "closed loop"])

    def test_opening_leaves_zeroed_sensors_alone(self) -> None:
        for channel in self.open(zeroed=True):
            self.assertEqual(channel.log, ["closed loop"])


class AlignmentTest(unittest.TestCase):
    def run_align(self, start, settings=AlignmentSettings(), **changes):
        """The result, and the signal reached relative to the peak."""
        setup = fast_setup(position=Position(*start), **changes)
        stage, lockin, _ = simulated_instruments(setup)
        result = align(stage, lockin, settings)
        reached = setup.signal()
        setup.position = setup.optimum
        return result, reached / setup.signal()

    def test_finds_optimum_for_several_starts(self) -> None:
        for start in ((10, 10, 10), (14.5, 6, 10), (9, 12, 13), (12.1, 8.7, 11.5)):
            result, reached = self.run_align(start)
            self.assertGreater(reached, 0.97, start)
            self.assertLess(len(result.history), 100)
            self.assertEqual((result.edge_axes, result.returned_to_start), ((), False))

    def test_noisy_readings(self) -> None:
        optimum = np.array(VirtualSetup().optimum)
        for seed in range(6):
            start = optimum + np.random.default_rng(seed).uniform(-2.5, 2.5, 3)
            result, reached = self.run_align(start, fluctuation=0.06, rng=np.random.default_rng(seed))
            self.assertGreater(reached, 0.9, seed)

    def test_stays_at_the_peak(self) -> None:
        result, reached = self.run_align(VirtualSetup().optimum, fluctuation=0.1)
        self.assertGreater(reached, 0.95)

    def test_walks_chip_axes(self) -> None:
        self.assertEqual(chip_position(Position(1, 2, 3)), Position(2, 3, 1))
        result, _ = self.run_align((10, 10, 10), AlignmentSettings(axes=("x",)))  # chip x: stage y
        moved = {axis for p in result.history for axis in "xyz" if getattr(p.position, axis) != 10}
        self.assertEqual(moved, {"y"})
        self.assertEqual({p.axis for p in result.history}, {None, "x"})

    def test_stays_in_window_and_reports_edge(self) -> None:
        # The peak is at stage y = 8.7, outside the window of 10-14 around the start
        result, _ = self.run_align((12.1, 12, 11.5), AlignmentSettings(coupler_size_um=4))
        ys = [point.position.y for point in result.history]
        self.assertTrue(10 - 1e-9 <= min(ys) and max(ys) <= 14 + 1e-9)
        self.assertIn("x", result.edge_axes)

    def test_interrupt_returns_to_best(self) -> None:
        stage, lockin, _ = simulated_instruments(fast_setup())
        seen = []

        def stop(point) -> None:
            seen.append(point)
            if len(seen) == 8:
                raise KeyboardInterrupt

        align(stage, lockin, on_point=stop)
        self.assertEqual(stage.position, max(seen[:8], key=lambda p: p.reading.r).position)

    def test_stage_limits(self) -> None:
        stage, *_ = simulated_instruments(fast_setup())
        center(stage)
        self.assertEqual(stage.position, Position(10, 10, 10))
        with self.assertRaises(ValueError):
            stage.move_to(Position(21, 0, 0))
        stage.close()
        self.assertEqual(stage.position, Position(0, 0, 0))


class ScanTest(unittest.TestCase):
    settings = ScanSettings(194.95, 195.05, 1.0, average_time_s=0.05)

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()

    def scan(self, **kwargs: object):
        stage, lockin, laser = simulated_instruments(fast_setup())
        lockin.configure(LockInSettings())
        arguments = {"sample": "chip A/3", "stage": stage, "store": self.store} | kwargs
        return run_scan(laser, lockin, self.settings, **arguments)

    def test_frequencies(self) -> None:
        self.assertEqual(len(self.settings.frequencies_thz), 101)
        down = ScanSettings(195.05, 194.95, 1.0).frequencies_thz
        np.testing.assert_allclose(down, self.settings.frequencies_thz[::-1])

    def test_scan_is_sealed_as_an_entry(self) -> None:
        result = self.scan(tags="fringes, polarizer", notes="test run", preview=Figure())
        entry = self.store.get(result.entry.id)
        data = read_table(entry)
        self.assertEqual(len(data), 101)
        self.assertAlmostEqual(data["frequency_thz"][data["r"].argmax()], 195.0, delta=2e-3)
        self.assertEqual((entry.meta["status"], entry.meta["points"]), ("completed", 101))
        self.assertEqual(entry.tags, ("fringes", "laser-scan", "polarizer", "simulated"))
        self.assertEqual((entry.name, entry.notes), ("chip A/3 laser scan 194.9500-195.0500 THz", "test run"))
        self.assertIsNotNone(entry.preview)
        self.assertEqual(entry.verify(), [])
        self.assertEqual((entry.priority, len(self.store.find())), (-1, 0))  # simulated: hidden

    def test_stopped_scan_keeps_points(self) -> None:
        for error in (KeyboardInterrupt, RuntimeError):
            count = 0

            def stop(point) -> None:
                nonlocal count
                count += 1
                if count == 10:
                    raise error

            with self.subTest(error=error.__name__):
                if error is KeyboardInterrupt:  # sealed with what was taken
                    entry = self.scan(on_point=stop).entry
                    self.assertEqual((len(read_table(entry)), entry.meta["status"]), (10, "interrupted"))
                else:  # kept as a draft
                    with self.assertRaises(RuntimeError):
                        self.scan(on_point=stop)
                    (draft,) = self.store.drafts()
                    rows = np.genfromtxt(draft.path(TABLE), delimiter=",", names=True)
                    self.assertEqual(len(rows), 10)

    def test_rejects_range_outside_laser(self) -> None:
        stage, lockin, laser = simulated_instruments(fast_setup())
        with self.assertRaises(ValueError):
            run_scan(laser, lockin, ScanSettings(180, 181, 1), sample="s", store=self.store)


if __name__ == "__main__":
    unittest.main()
