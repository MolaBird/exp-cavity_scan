"""Hardware-free checks. Run from the repository root: python -m unittest"""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import datman as dm
import numpy as np
from matplotlib.figure import Figure

from alignment import AlignmentSettings, align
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

    def __init__(self, volts: float) -> None:
        self.volts, self.log = volts, []

    def GetOutputVoltage(self) -> float:
        return self.volts

    def SetOutputVoltage(self, volts: float) -> None:
        self.volts = volts
        self.log.append(volts)

    def SetPositionControlMode(self, mode: str) -> None:
        self.log.append(mode)

    def DisableDevice(self) -> None:
        self.log.append("off")

    def StopPolling(self) -> None:
        pass


def fake_stage(*volts: float) -> PiezoStage:
    stage = object.__new__(PiezoStage)
    stage._api = SimpleNamespace(Decimal=float, OpenLoop="open loop")
    stage._channels = [FakeChannel(v) for v in volts]
    stage._device = SimpleNamespace(Disconnect=lambda _: None)
    return stage


class StageCloseTest(unittest.TestCase):
    def test_close_ramps_voltages_to_zero(self) -> None:
        stage = fake_stage(73.0, 0.0, 30.0)
        channels = stage._channels
        stage.close()
        for channel, start in zip(channels, (73.0, 0.0, 30.0)):
            self.assertEqual(channel.log[0], "open loop")
            self.assertEqual(channel.log[-2:], [0.0, "off"])
            ramp = [start, *channel.log[1:-1]]
            self.assertTrue(all(0 <= a - b <= RAMP_STEP_V + 1e-9 for a, b in zip(ramp, ramp[1:])))
        self.assertEqual((stage._channels, stage._device), ([], None))

    def test_close_disconnects_even_if_zeroing_fails(self) -> None:
        stage = fake_stage(50.0)
        stage._channels[0].SetOutputVoltage = lambda _: None  # the voltage stays at 50 V
        with self.assertRaises(RuntimeError):
            stage.close()
        self.assertEqual((stage._channels, stage._device), ([], None))


class AlignmentTest(unittest.TestCase):
    def test_finds_optimum_for_several_starts(self) -> None:
        for x, y in ((10, 10), (14.5, 6), (9, 12), (12.1, 8.7)):
            setup = fast_setup(position=Position(x, y, 10))
            stage, lockin, *_ = simulated_instruments(setup)
            result = align(stage, lockin)
            reached = setup.signal()
            setup.position = setup.optimum
            self.assertGreater(reached / setup.signal(), 0.97, (x, y))
            self.assertLess(len(result.history), 50)
            self.assertEqual(result.edge_axes, ())

    def test_wrong_direction_costs_one_point(self) -> None:
        setup = fast_setup(position=Position(10, 8.7, 11.5), optimum=Position(8.5, 8.7, 11.5))
        stage, lockin, *_ = simulated_instruments(setup)
        settings = AlignmentSettings(axes=("x",), steps_um=(0.5,))
        xs = [point.position.x for point in align(stage, lockin, settings).history]
        self.assertEqual(xs[:6], [10, 10.5, 9.5, 9, 8.5, 8])

    def test_stays_in_window_and_reports_edge(self) -> None:
        setup = fast_setup(position=Position(8, 8.7, 10))
        stage, lockin, *_ = simulated_instruments(setup)
        result = align(stage, lockin, AlignmentSettings(coupler_size_um=4))
        xs = [point.position.x for point in result.history]
        self.assertTrue(6 <= min(xs) and max(xs) == 10)
        zs = [point.position.z for point in result.history]
        self.assertTrue(8 <= min(zs) <= 10 < max(zs) <= 12)
        self.assertIn("x", result.edge_axes)

    def test_axis_left_out_does_not_move(self) -> None:
        stage, lockin, *_ = simulated_instruments(fast_setup())
        result = align(stage, lockin, AlignmentSettings(axes=("x", "y")))
        self.assertTrue(all(point.position.z == 10 for point in result.history))

    def test_interrupt_returns_to_best(self) -> None:
        stage, lockin, *_ = simulated_instruments(fast_setup())
        seen = []

        def stop(point) -> None:
            seen.append(point)
            if len(seen) == 8:
                raise KeyboardInterrupt

        align(stage, lockin, on_point=stop)
        self.assertEqual(stage.position, max(seen, key=lambda p: p.reading.r).position)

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
        stage, lockin, laser, _ = simulated_instruments(fast_setup())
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
        stage, lockin, laser, _ = simulated_instruments(fast_setup())
        with self.assertRaises(ValueError):
            run_scan(laser, lockin, ScanSettings(180, 181, 1), sample="s", store=self.store)


if __name__ == "__main__":
    unittest.main()
