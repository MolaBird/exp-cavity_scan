"""Live signal: watch the lock-in, then keep the trace as a datman entry, or not.

`live_signal()` shows the signal of the last minute with its distribution, mean and std, until
it is interrupted, and returns the whole trace. `trace.show(10, 25)` gives the statistics of
10-25 s, `trace.save(...)` keeps the trace; without it, the trace is gone with the kernel.
"""

import time
from dataclasses import asdict

import datman as dm
import numpy as np
from IPython.display import Image, display

from instruments.lockin import LockIn, Reading
from plotting import SignalPlot, shown_width, si
from storage import timestamp


class SignalTrace:
    """Every reading of a live signal, with the time since its start."""

    def __init__(self, lockin: LockIn, average_time_s: float) -> None:
        self.unit = lockin.settings.unit
        self.lockin_settings = asdict(lockin.settings)
        self.average_time_s = average_time_s
        self.simulated = bool(lockin.describe()["simulated"])
        self.started = timestamp()
        self.time_s: list[float] = []
        self.readings: list[Reading] = []

    def __repr__(self) -> str:
        duration = self.time_s[-1] if self.time_s else 0.0
        return f"<SignalTrace: {len(self.readings)} readings over {duration:.1f} s>"

    def add(self, time_s: float, reading: Reading) -> None:
        self.time_s.append(time_s)
        self.readings.append(reading)

    def stats(self, start_s: float | None = None, stop_s: float | None = None) -> dict[str, float]:
        """Mean, std and count of R between two times (s from the start; None: either end)."""
        r = np.array([reading.r for reading in self.readings])
        chosen = r[self._mask(start_s, stop_s)]
        if len(chosen) == 0:
            raise ValueError("No readings in that range")
        std = float(chosen.std(ddof=1)) if len(chosen) > 1 else 0.0
        return {
            "mean": float(chosen.mean()),
            "std": std,
            "relative_std": std / float(chosen.mean()),
            "count": int(len(chosen)),
            "start_s": float(start_s if start_s is not None else self.time_s[0]),
            "stop_s": float(stop_s if stop_s is not None else self.time_s[-1]),
        }

    def figure(self, start_s: float | None = None, stop_s: float | None = None) -> SignalPlot:
        plot = SignalPlot(self.unit, title=self._title(), show=False)
        plot.time_s, plot.signal = self.time_s, [reading.r for reading in self.readings]
        plot.range_s = (
            start_s if start_s is not None else self.time_s[0],
            stop_s if stop_s is not None else self.time_s[-1],
        )
        return plot

    def show(self, start_s: float | None = None, stop_s: float | None = None) -> None:
        """The whole trace, with the statistics of the readings between two times."""
        plot = self.figure(start_s, stop_s)
        display(Image(plot.png(), width=shown_width(plot.figure)))

    def save(
        self,
        name: str = "",
        *,
        sample: str = "",
        tags: str = "",
        notes: str = "",
        start_s: float | None = None,
        stop_s: float | None = None,
        store: dm.Store | None = None,
    ) -> dm.Entry:
        """Keep the whole trace as an entry; the range chosen gives the statistics in its metadata."""
        columns = {
            "time_s": self.time_s,
            **{key: [getattr(r, key) for r in self.readings] for key in ("x", "y", "r", "phase_deg", "r_std")},
            "reference_hz": [r.reference_hz for r in self.readings],
            "overload": [int(r.overload) for r in self.readings],
        }
        stats = self.stats(start_s, stop_s)
        duration = self.time_s[-1] if self.time_s else 0.0
        entry = (store or dm.store()).save(
            name or f"{sample + ' ' if sample else ''}live signal, {duration:.0f} s",
            {"signal.csv": columns},
            meta={
                "sample": sample,
                "simulated": self.simulated,
                "started": self.started,
                "average_time_s": self.average_time_s,
                "lockin": self.lockin_settings,
                "signal_unit": f"{self.unit} rms",
                "readings": len(self.readings),
                "selection": stats,
            },
            tags=["live-signal", tags] + ["simulated"] * self.simulated,
            notes=notes,
            priority=-1 if self.simulated else 0,
            preview=self.figure(start_s, stop_s).png(),
        )
        print(f"Saved as {entry.id}: {entry.name}")
        return entry

    def _mask(self, start_s: float | None, stop_s: float | None) -> np.ndarray:
        time_s = np.array(self.time_s)
        low = -np.inf if start_s is None else start_s
        high = np.inf if stop_s is None else stop_s
        return (time_s >= low) & (time_s <= high)

    def _title(self) -> str:
        return "Live signal" + (" (simulated)" if self.simulated else "")


def live_signal(
    lockin: LockIn,
    *,
    duration_s: float = 600.0,
    average_time_s: float = 0.1,
    window_s: float = 60.0,
) -> SignalTrace:
    """Show R until `duration_s` has passed or the kernel is interrupted; return every reading.

    The plot shows the last `window_s`, with its distribution, mean and std.
    """
    trace = SignalTrace(lockin, average_time_s)
    plot = SignalPlot(lockin.settings.unit, title=trace._title())
    plot.window_s = window_s
    started = time.monotonic()
    try:
        while (elapsed := time.monotonic() - started) < duration_s:
            reading = lockin.read(average_time_s)
            trace.add(elapsed, reading)
            plot.title = _reading_title(reading, lockin)
            plot.add(elapsed, reading.r)
    except KeyboardInterrupt:
        pass
    plot.redraw()
    print(f"{trace}. trace.show(start_s, stop_s) for a range; trace.save(name, ...) keeps it")
    return trace


def _reading_title(reading: Reading, lockin: LockIn) -> str:
    simulated = " (simulated)" if lockin.describe()["simulated"] else ""
    overload = ", INPUT OVERLOAD" if reading.overload else ""
    return (
        f"R = {si(reading.r, lockin.settings.unit)}, phase = {reading.phase_deg:.1f}°, "
        f"reference = {reading.reference_hz:.1f} Hz{overload}{simulated}"
    )
