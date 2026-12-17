"""Hardware-free checks. Run from the repository root: python -m unittest"""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from alignment import AlignmentSettings, align
from instruments.lockin import SETTLING_99, LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from instruments.stage import Position, center
from scan import ScanSettings, run_scan
from storage import load_scan


def fast_setup(**changes: object) -> VirtualSetup:
    return replace(VirtualSetup(time_scale=0.0), **changes)


class LockInSettingsTest(unittest.TestCase):
    def test_settling_table_matches_filter_response(self) -> None:
        for order, t in enumerate(SETTLING_99, start=1):
            remaining = math.exp(-t) * sum(t**k / math.factorial(k) for k in range(order))
            self.assertAlmostEqual(remaining, 0.01, delta=2e-4)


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


class ScanTest(unittest.TestCase):
    settings = ScanSettings(194.95, 195.05, 1.0, average_time_s=0.05)

    def run_in(self, directory: str, **kwargs: object):
        stage, lockin, laser, _ = simulated_instruments(fast_setup())
        lockin.configure(LockInSettings())
        arguments = {"directory": directory, "sample": "chip A/3", "stage": stage} | kwargs
        return run_scan(laser, lockin, self.settings, **arguments)

    def test_frequencies(self) -> None:
        self.assertEqual(len(self.settings.frequencies_thz), 101)
        down = ScanSettings(195.05, 194.95, 1.0).frequencies_thz
        np.testing.assert_allclose(down, self.settings.frequencies_thz[::-1])

    def test_scan_is_saved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_in(directory)
            data, metadata = load_scan(result.path)
        self.assertEqual(len(data), 101)
        self.assertAlmostEqual(data["frequency_thz"][data["r"].argmax()], 195.0, delta=2e-3)
        self.assertEqual((metadata["status"], metadata["simulated"]), ("completed", True))
        self.assertIn("chip-A-3", result.path.name)

    def test_stopped_scan_keeps_points(self) -> None:
        for error, status in ((KeyboardInterrupt, "interrupted"), (RuntimeError, "failed")):
            count = 0

            def stop(point) -> None:
                nonlocal count
                count += 1
                if count == 10:
                    raise error

            with tempfile.TemporaryDirectory() as directory:
                try:
                    self.run_in(directory, on_point=stop)
                except RuntimeError:
                    pass
                data, metadata = load_scan(next(Path(directory).rglob("*.csv")))
            self.assertEqual((len(data), metadata["status"]), (10, status))

    def test_rejects_range_outside_laser(self) -> None:
        stage, lockin, laser, _ = simulated_instruments(fast_setup())
        with self.assertRaises(ValueError):
            run_scan(laser, lockin, ScanSettings(180, 181, 1), directory=".", sample="s")


if __name__ == "__main__":
    unittest.main()
