"""The continuous scan: the cutting of the sample stream, the stop button, and simulated runs."""

import contextlib
import io
import signal
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import datman as dm
import numpy as np

from continuous_scan import ContinuousScan, resume_or_start_continuous, sample_chunks, stop_button_sets, windows
from dither import plan_dither, playing, whole_periods
from fringes import compare_fringes
from instruments.lockin import LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from manual_scan import ManualSettings
from storage import read_table
from tests.test_fringes import StraySetup

SETTINGS = ManualSettings(sample="chip A/3")
PATH = "/dev1/demods/0/sample"
RATE_HZ = 837.0535888671875
TICKS = 71680  # of the device clock between two samples at that rate


def samples(start: int, count: int, *, lost_after: int | None = None) -> dict[str, np.ndarray]:
    """Samples numbered from `start`: x is the number, the monitor reads 1 mV per sample."""
    index = np.arange(start, start + count)
    ticks = index * TICKS + (0 if lost_after is None else (index > lost_after) * 5 * TICKS)
    return {
        "x": index * 1e-6,
        "y": np.zeros(count),
        "frequency": np.full(count, 500.0),
        "auxin0": -index * 1e-3,
        "timestamp": ticks.astype(np.uint64),
        "phase": np.zeros(count),  # the stream holds more than is used
    }


class FakeServer:
    """Stands in for the data server: hands out the stream in chunks of uneven size."""

    def __init__(self, sizes: list[int], *, lost_after: int | None = None) -> None:
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.chunks = [samples(int(start), size, lost_after=lost_after) for start, size in zip(starts, sizes)]
        self.calls: list[str] = []

    def subscribe(self, path: str) -> None:
        self.calls.append("subscribe")

    def unsubscribe(self, path: str) -> None:
        self.calls.append("unsubscribe")

    def sync(self) -> None:
        self.calls.append("sync")

    def poll(self, *arguments: float) -> dict:
        self.calls.append("poll")
        return {PATH: self.chunks.pop(0)} if self.chunks else {}


class FakeMFLI:
    """A lock-in that is not simulated, as far as the continuous scan uses it."""

    def __init__(self, server: FakeServer) -> None:
        self._session, self._sample_path = SimpleNamespace(daq_server=server), PATH
        self.settings = LockInSettings(time_constant_s=1e-6, filter_order=4, sample_rate_hz=RATE_HZ)

    def describe(self) -> dict:
        return {"model": "fake", "id": "dev1", "simulated": False}

    def _overloaded(self) -> bool:
        return False


class WindowsTest(unittest.TestCase):
    def test_cuts_the_stream_into_windows_one_after_the_other(self) -> None:
        chunks = FakeServer([5, 3, 9, 1, 12]).chunks
        cut = list(windows(chunks, 7))
        self.assertEqual([list(np.round(w["x"] * 1e6)) for w in cut], [list(range(0, 7)), list(range(7, 14)), list(range(14, 21)), list(range(21, 28))])
        for window in cut:  # every column holds the same samples
            np.testing.assert_allclose(window["auxin0"], -window["x"] * 1e3)
            self.assertEqual(window["timestamp"].dtype, np.uint64)

    def test_a_window_with_lost_samples_is_marked(self) -> None:
        cut = list(windows(FakeServer([10, 10, 10], lost_after=12).chunks, 10))
        self.assertEqual([w is None for w in cut], [False, True, False])

    def test_a_gap_between_two_windows_loses_nothing(self) -> None:
        cut = list(windows(FakeServer([10, 10], lost_after=9).chunks, 10))
        self.assertEqual([w is None for w in cut], [False, False])


class StreamTest(unittest.TestCase):
    def test_subscribes_drops_the_old_samples_and_unsubscribes(self) -> None:
        server = FakeServer([4, 4, 4])
        lockin = FakeMFLI(server)
        chunks = list(sample_chunks(lockin, lambda: not server.chunks))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(server.calls, ["subscribe", "sync", "poll", "poll", "poll", "unsubscribe"])

    def test_unsubscribes_when_it_is_closed_early(self) -> None:
        server = FakeServer([4, 4, 4])
        chunks = sample_chunks(FakeMFLI(server), lambda: False)
        next(chunks)
        chunks.close()
        self.assertEqual(server.calls[-1], "unsubscribe")


class ScanTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = dm.Store(Path(folder.name), project="test", author="tester").init()
        self.setup = StraySetup(time_scale=0.0, position=VirtualSetup().optimum, noise_v=2e-6)
        self.stage, self.lockin, _ = simulated_instruments(self.setup)
        self.lockin.configure(LockInSettings(time_constant_s=0.01, filter_order=4))

    def new(self, settings: ManualSettings = SETTINGS, **options: float) -> ContinuousScan:
        return ContinuousScan(self.lockin, self.stage, settings, **options, store=self.store, show=False)

    def run_points(self, scan: ContinuousScan, count: int, start_ma: float = 55.0, step_ma: float = 0.2) -> None:
        """Run until `count` more points: the knob turns by `step_ma` a point, then the cell is stopped."""
        first = len(scan.points)

        def read() -> tuple:
            taken = len(scan.points) - first
            current = start_ma + step_ma * taken
            self.setup.wavenumber = -0.13573 * (current - 80) - 0.000413 * (current - 80) ** 2
            if taken == count - 1:
                signal.raise_signal(signal.SIGINT)  # the stop button, during the last point
            return self.lockin.read(1.0), np.array([current / -100])

        with mock.patch.object(scan, "_simulated_read", read):
            scan.run()

    def finish(self, scan: ContinuousScan) -> dm.Entry:
        with contextlib.redirect_stdout(io.StringIO()):
            return scan.finish()


class RealPathTest(ScanTest):
    """The lock-in's stream, from a fake data server, into points."""

    def test_points_average_signal_and_current_over_the_same_samples(self) -> None:
        count = round(whole_periods(1.0, plan_dither(self.stage.position.x)) * RATE_HZ)
        server = FakeServer([300] * 9)  # 2700 samples: three windows of 838 and a rest
        scan = self.read_all(server)
        self.assertEqual(count, 838)
        self.assertEqual(len(scan.points), 3)
        for number, point in enumerate(scan.points):
            middle = number * count + (count - 1) / 2
            self.assertAlmostEqual(point.x, middle * 1e-6)
            self.assertAlmostEqual(point.current_ma, middle * 1e-3 * 100)
        self.assertEqual(server.calls[-1], "unsubscribe")
        self.assertEqual(scan.swept, 3)
        self.assertEqual(scan.left_out, 0)

    def test_a_reading_with_lost_samples_is_left_out_and_counted(self) -> None:
        scan = self.read_all(FakeServer([300] * 9, lost_after=1000))
        self.assertEqual(len(scan.points), 2)
        self.assertEqual(scan.left_out, 1)
        self.assertEqual(self.finish(scan).meta["scan"]["continuous"], {"points": 2, "signal_delay_s": 4e-6, "readings_left_out": 1})

    def test_unsubscribes_when_saving_fails(self) -> None:
        server = FakeServer([300] * 9)
        scan = ContinuousScan(FakeMFLI(server), self.stage, SETTINGS, store=self.store, show=False)
        with mock.patch.object(scan, "_save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            scan.run()
        self.assertEqual(server.calls[-1], "unsubscribe")
        self.assertIn("disk full", scan._status.value)
        self.assertFalse(scan._read_button.disabled)

    def read_all(self, server: FakeServer) -> ContinuousScan:
        """Run until the fake stream is used up, then the stop button."""
        scan = ContinuousScan(FakeMFLI(server), self.stage, SETTINGS, store=self.store, show=False)
        poll = server.poll

        def poll_then_stop(*arguments: float) -> dict:
            if not server.chunks:
                signal.raise_signal(signal.SIGINT)
            return poll(*arguments)

        with mock.patch.object(server, "poll", poll_then_stop):
            scan.run()
        return scan


class SimulatedRunTest(ScanTest):
    def test_reads_until_the_stop_button_and_keeps_the_last_point_whole(self) -> None:
        scan = self.new()
        handler = signal.getsignal(signal.SIGINT)
        self.run_points(scan, 5)
        self.assertEqual(len(scan.points), 5)
        self.assertEqual(len(read_table(scan.draft)), 5)
        self.assertIs(signal.getsignal(signal.SIGINT), handler)
        self.assertIn("Paused at 5 points", scan._status.value)
        self.assertFalse(scan._read_button.disabled or scan._finish_button.disabled)
        self.assertIsNotNone(playing(self.stage))  # chip z shakes until Finish

    def test_running_again_goes_on_with_the_same_run(self) -> None:
        scan = self.new()
        self.run_points(scan, 3)
        first = playing(self.stage)
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("manual_scan.display"):
            again = resume_or_start_continuous(scan, self.lockin, self.stage, SETTINGS)
        self.assertIs(again, scan)
        self.run_points(again, 4, start_ma=55.6)
        self.assertIs(playing(self.stage), first)
        entry = self.finish(scan)
        self.assertIsNone(playing(self.stage))
        self.assertEqual(len(read_table(entry)), 7)
        self.assertEqual(entry.meta["scan"]["continuous"]["points"], 7)
        self.assertIn("back to back", entry.meta["scan"]["laser"])
        self.assertAlmostEqual(entry.meta["scan"]["continuous"]["signal_delay_s"], 0.04)
        with contextlib.redirect_stdout(io.StringIO()):  # after Finish, a new run
            self.assertIsNot(resume_or_start_continuous(scan, self.lockin, self.stage, SETTINGS), scan)

    def test_the_buttons_are_off_while_it_runs(self) -> None:
        scan = self.new()
        seen = []
        save = scan._save
        with mock.patch.object(scan, "_save", lambda point: (seen.append((scan._read_button.disabled, scan._finish_button.disabled)), save(point))):
            self.run_points(scan, 2)
        self.assertEqual(seen, [(True, True)] * 2)

    def test_a_click_between_two_runs_is_a_point_of_the_same_run(self) -> None:
        scan = self.new()
        self.run_points(scan, 2)
        scan.read_point()
        self.run_points(scan, 2, start_ma=56)
        meta = self.finish(scan).meta
        self.assertEqual((meta["points"], meta["scan"]["continuous"]["points"]), (5, 4))

    def test_only_clicks_leave_the_entry_as_a_dithered_scan(self) -> None:
        scan = self.new()
        scan.read_point()
        meta = self.finish(scan).meta
        self.assertNotIn("continuous", meta["scan"])
        self.assertIn("tuned by hand", meta["scan"]["laser"])

    def test_the_dither_cancels_the_fringes(self) -> None:
        scan = self.new()
        self.run_points(scan, 26)
        self.finish(scan)
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("fringes.display"):
            (fit,) = compare_fringes([scan]).values()
        self.assertLess(fit.contrast, 0.005)
        self.assertEqual(len(scan.points), 26)

    def test_stops_after_the_time_given(self) -> None:
        scan = self.new()
        scan.run(duration_s=0)
        self.assertEqual(scan.points, [])
        self.assertIn("Paused at 0 points", scan._status.value)

    def test_refuses_a_filter_that_delays_the_signal_too_much(self) -> None:
        self.lockin.configure(LockInSettings(time_constant_s=0.1, filter_order=4))
        scan = self.new()
        with self.assertRaisesRegex(ValueError, "delays the signal by 0.40 s.*time_constant_s=0.01"):
            scan.run()
        self.assertIsNone(playing(self.stage))
        self.lockin.configure(LockInSettings(time_constant_s=0.1, filter_order=1))  # a tenth of a point
        self.run_points(scan, 1)

    def test_a_finished_scan_does_not_run(self) -> None:
        scan = self.new()
        self.finish(scan)
        with self.assertRaises(RuntimeError):
            scan.run()

    def test_where_the_stop_button_cannot_be_caught_it_still_pauses(self) -> None:
        scan = self.new()

        def read() -> tuple:
            if len(scan.points) == 2:
                raise KeyboardInterrupt
            return self.lockin.read(1.0), np.array([-0.55])

        with mock.patch.object(scan, "_simulated_read", read):
            scan.run()
        self.assertEqual(len(scan.points), 2)
        self.assertEqual(self.stage.position, VirtualSetup().optimum)  # back from the simulated sine

    def test_outside_the_main_thread_the_interrupt_is_left_alone(self) -> None:
        handler, errors = signal.getsignal(signal.SIGINT), []

        def use() -> None:
            try:
                with stop_button_sets(threading.Event()):
                    pass
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=use)
        thread.start()
        thread.join()
        self.assertEqual(errors, [])
        self.assertIs(signal.getsignal(signal.SIGINT), handler)


if __name__ == "__main__":
    unittest.main()
