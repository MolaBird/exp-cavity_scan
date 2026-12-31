"""Test phase: the dithered manual scan read continuously, a point every `average_time_s` while the
laser current is turned by hand, so that no time goes into clicks. Uses the core modules and
`dither.py`, changes none.

`ContinuousScan.run()` reads point after point, back to back, until the cell is stopped; running it
again goes on with the same run. A point averages the signal and the current over the same samples:
its current is the mean of what the knob swept meanwhile, so the speed of the knob sets the distance
between points.

The lock-in's filter delays the signal against the current by order x time constant (0.04 s for
10 ms and order 4). `run` refuses a filter that delays it by more than a quarter of a point.
"""

import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from typing import Any

import numpy as np

from dither import DITHER_HZ, DITHER_UM, DitherScan, playing, start_dither, whole_periods
from instruments.lockin import MFLI, LockIn, Reading, average_samples
from instruments.stage import Stage
from manual_scan import LockInPoint, ManualSettings, resume_or_start
from plotting import si

Samples = dict[str, np.ndarray]  # of the lock-in's demodulator, by name
KEYS = ("x", "y", "frequency", "auxin0", "timestamp")
POLL_S = 0.1  # the longest wait for new samples: a stop is noticed within this
MAX_DELAY = 0.25  # of a point: the most the filter may delay the signal against the current


class ContinuousScan(DitherScan):
    """A dithered manual scan that `run()` reads continuously. While it does not run, "Read point"
    reads single points as before and "Finish" seals the run."""

    swept = 0  # points read by `run`; the others by a click
    left_out = 0  # readings left out because the lock-in lost samples in them

    def run(self, duration_s: float = 3600.0) -> None:
        """Read point after point until the cell is stopped or `duration_s` has passed.

        Stopping (the stop button of the cell, which interrupts the kernel) lets the point being
        saved finish and drops the reading under way. Chip z goes on shaking until Finish.
        """
        if self.finished:
            raise RuntimeError("This scan is finished: rerun the cell to start a new one")
        self._check_filter()
        stop, deadline = threading.Event(), time.monotonic() + duration_s

        def done() -> bool:
            return stop.is_set() or time.monotonic() >= deadline

        _, label = self.settings.signal
        self._read_button.disabled = self._finish_button.disabled = True
        self._status.value = "Reading until the cell is stopped..."
        try:
            with stop_button_sets(stop), closing(self._points(done)) as points:
                for point in points:
                    self.swept += 1
                    self._save(point)
                    self.plot.add(point.current_ma, point.r)
                    step = point.current_ma - self.points[-2].current_ma if len(self.points) > 1 else 0.0
                    self._status.value = (
                        f"Reading until the cell is stopped: {len(self.points)} points. Last: "
                        f"{point.current_ma:.3f} mA ({step:+.3f} mA), {label} = "
                        f"{si(point.r, self.lockin.settings.unit)}{', INPUT OVERLOAD' * point.overload}"
                    )
        except KeyboardInterrupt:  # where the stop button could not be caught: see `stop_button_sets`
            pass
        except Exception as error:
            self._status.value = f"Stopped by {type(error).__name__}: {error}"
            raise
        finally:
            self._read_button.disabled = self._finish_button.disabled = False
        draft = f" Draft {self.draft.id}" if self.draft else ""
        self._status.value = f"Paused at {len(self.points)} points: run the cell again to go on, or Finish.{draft}"

    def _check_filter(self) -> None:
        settings, average_s = self.lockin.settings, self.settings.average_time_s
        delay_s = settings.filter_order * settings.time_constant_s
        if delay_s > MAX_DELAY * average_s:
            raise ValueError(
                f"The lock-in's filter (order {settings.filter_order}, {settings.time_constant_s:.3g} s) delays the "
                f"signal by {delay_s:.2f} s, too long for points of {average_s:.3g} s read back to back: "
                "use time_constant_s=0.01 with filter_order=4, or a longer average_time_s"
            )

    def _points(self, done: Callable[[], bool]) -> Iterator[LockInPoint]:
        """Points read back to back, with chip z shaken, until `done()`."""
        self.dither = playing(self.stage) or start_dither(self.stage, self.amplitude_um, self.frequency_hz)
        if self.simulated:  # the reading of a click, one after the other
            while not done():
                yield self._read()
            return
        rate = self.lockin.settings.sample_rate_hz
        count = round(whole_periods(self.settings.average_time_s, self.dither) * rate)
        with closing(sample_chunks(self.lockin, done)) as chunks:
            for window in windows(chunks, count):
                if window is None:
                    self.left_out += 1
                    continue
                overload = self.lockin._overloaded()
                reading = average_samples(window["x"], window["y"], window["frequency"], overload=overload)
                yield self._point(reading, window["auxin0"])

    def _point(self, reading: Reading, monitor: np.ndarray) -> LockInPoint:
        return LockInPoint(
            **self._current(monitor),
            x=reading.x,
            y=reading.y,
            r=reading.r,
            phase_deg=reading.phase_deg,
            r_std=reading.r_std,
            reference_hz=reading.reference_hz,
            overload=int(reading.overload),
        )

    def _metadata(self) -> dict[str, Any]:
        meta = super()._metadata()
        if self.swept:
            settings = self.lockin.settings
            meta["scan"]["laser"] = (
                "current turned by hand while points were read back to back, read from its monitor on Aux Input 1"
            )
            meta["scan"]["continuous"] = {
                "points": self.swept,
                "signal_delay_s": settings.filter_order * settings.time_constant_s,
                "readings_left_out": self.left_out,
            }
        return meta


def resume_or_start_continuous(
    previous: object,
    lockin: LockIn,
    stage: Stage | None,
    settings: ManualSettings,
    amplitude_um: float = DITHER_UM,
    frequency_hz: float = DITHER_HZ,
) -> ContinuousScan:
    """The open continuous scan if there is one, else a new one: only Finish ends a run."""
    if isinstance(previous, ContinuousScan) and previous.points and not previous.finished:
        return resume_or_start(previous, lockin, stage, settings)
    return ContinuousScan(lockin, stage, settings, amplitude_um, frequency_hz)


@contextmanager
def stop_button_sets(flag: threading.Event) -> Iterator[None]:
    """While the block runs, an interrupt of the kernel sets `flag` instead of raising at whatever
    line is running, which could leave half a point in the draft."""
    try:
        previous = signal.signal(signal.SIGINT, lambda *_: flag.set())
    except ValueError:  # not in the main thread: the interrupt is raised as usual
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def sample_chunks(lockin: MFLI, done: Callable[[], bool]) -> Iterator[Samples]:
    """The samples of the lock-in as they arrive, from one settling time after the start until `done()`."""
    server, path = lockin._session.daq_server, lockin._sample_path
    server.subscribe(path)
    try:
        time.sleep(lockin.settings.settling_time_s)
        server.sync()  # drop samples from before this point
        while not done():
            data = server.poll(POLL_S, 100, 0, True)
            if path in data:
                yield data[path]
    finally:
        server.unsubscribe(path)


def windows(chunks: Iterable[Samples], count: int) -> Iterator[Samples | None]:
    """Cut the samples into windows of `count`, one after the other. None stands for a window in
    which the lock-in lost samples: its timestamps are not evenly spaced."""
    held: Samples = {}
    for chunk in chunks:
        held = {key: np.concatenate([held[key], chunk[key]]) if held else chunk[key] for key in KEYS}
        while len(held["x"]) >= count:
            window = {key: values[:count] for key, values in held.items()}
            held = {key: values[count:] for key, values in held.items()}
            steps = np.diff(window["timestamp"].astype(np.int64))
            yield window if steps.size == 0 or steps.max() == steps.min() else None
