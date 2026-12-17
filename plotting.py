"""Live plots for the notebook. They work with any matplotlib backend."""

import io
import time
from collections import deque
from pathlib import Path

import matplotlib
from IPython.display import Image, display
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter, MaxNLocator

from alignment import AlignmentPoint, AlignmentSettings
from instruments.camera import Camera
from instruments.lockin import LockIn
from scan import ScanPoint, ScanSettings

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
AXIS_COLORS = {"x": BLUE, "y": ORANGE, "z": AQUA}
STYLE = {
    "figure.facecolor": "white",
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 2,
}


class LiveFigure:
    """Figure that redraws in place, at most once per `interval_s`."""

    def __init__(self, columns: int = 1, *, interval_s: float = 0.3, width: float = 8) -> None:
        with matplotlib.rc_context(STYLE):
            self.figure = Figure(figsize=(width, 4), layout="constrained")
            self.axes = list(self.figure.subplots(1, columns, squeeze=False)[0])
        self._interval_s = interval_s
        self._last_draw = 0.0
        self._handle = display(self._render(), display_id=True)

    def redraw(self, *, force: bool = False) -> None:
        if not force and time.monotonic() - self._last_draw < self._interval_s:
            return
        for axes in self.axes:
            axes.relim()
            axes.autoscale_view()
        if self._handle is not None:
            self._handle.update(self._render())
        self._last_draw = time.monotonic()

    def _render(self) -> Image:
        buffer = io.BytesIO()
        self.figure.savefig(buffer, format="png", dpi=100)
        return Image(buffer.getvalue())

    def save(self, path: str | Path) -> None:
        self.redraw(force=True)
        self.figure.savefig(path, dpi=200)


class AlignmentPlot(LiveFigure):
    """Left: signal along each axis. Right: signal at every step."""

    def __init__(self, settings: AlignmentSettings, lockin: LockIn) -> None:
        super().__init__(2, width=10)
        self._points: list[AlignmentPoint] = []
        axis_axes, trace_axes = self.axes
        self._lines = {
            axis: axis_axes.plot(
                [], [], "o", color=AXIS_COLORS[axis], markersize=8, markeredgecolor="white", label=axis
            )[0]
            for axis in settings.axes
        }
        axis_axes.set(xlabel="Offset from the start (µm)", ylabel="R (rms)")
        axis_axes.set_title("Signal along each axis" + _simulated_label(lockin))
        axis_axes.legend(loc="lower left")
        self._trace = trace_axes.plot([], [], color=BLUE, marker=".", markersize=8)[0]
        trace_axes.set(xlabel="Step", ylabel="R (rms)", title="Signal during the walk")
        trace_axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        for axes in self.axes:
            axes.yaxis.set_major_formatter(EngFormatter(lockin.settings.unit))

    def update(self, point: AlignmentPoint) -> None:
        self._points.append(point)
        self.redraw()

    def redraw(self, *, force: bool = False) -> None:
        if self._points:
            start = self._points[0].position
            for axis, line in self._lines.items():
                walked = [p for p in self._points if p.axis == axis]
                offsets = [getattr(p.position, axis) - getattr(start, axis) for p in walked]
                line.set_data(offsets, [p.reading.r for p in walked])
            signal = [point.reading.r for point in self._points]
            self._trace.set_data(range(len(signal)), signal)
        super().redraw(force=force)


class ScanPlot(LiveFigure):
    def __init__(self, settings: ScanSettings, lockin: LockIn, sample: str) -> None:
        super().__init__()
        self._points: list[ScanPoint] = []
        axes = self.axes[0]
        self._line = axes.plot([], [], color=BLUE, marker=".", markersize=5, linewidth=1.5)[0]
        axes.set_xlim(*sorted((settings.start_thz, settings.stop_thz)))
        axes.set(xlabel="Laser frequency (THz)", ylabel="R (rms)")
        axes.set_title(sample + _simulated_label(lockin))
        axes.ticklabel_format(axis="x", useOffset=False)
        axes.yaxis.set_major_formatter(EngFormatter(lockin.settings.unit))

    def update(self, point: ScanPoint) -> None:
        self._points.append(point)
        self._line.set_data(
            [p.frequency_thz for p in self._points], [p.r for p in self._points]
        )
        self.redraw()


def live_signal(
    lockin: LockIn,
    *,
    duration_s: float = 60.0,
    average_time_s: float = 0.1,
    history: int = 300,
) -> None:
    """Show R over time until `duration_s` has passed or the kernel is interrupted."""
    plot = LiveFigure()
    axes = plot.axes[0]
    line = axes.plot([], [], color=BLUE)[0]
    axes.set(xlabel="Time (s)", ylabel="R (rms)")
    axes.yaxis.set_major_formatter(EngFormatter(lockin.settings.unit))
    samples: deque[tuple[float, float]] = deque(maxlen=history)
    started = time.monotonic()
    try:
        while (elapsed := time.monotonic() - started) < duration_s:
            reading = lockin.read(average_time_s)
            samples.append((elapsed, reading.r))
            line.set_data(*zip(*samples))
            axes.set_title(
                f"R = {EngFormatter(lockin.settings.unit, places=2)(reading.r)}, "
                f"phase = {reading.phase_deg:.1f}°, reference = {reading.reference_hz:.1f} Hz"
                + (", INPUT OVERLOAD" if reading.overload else "")
                + _simulated_label(lockin)
            )
            plot.redraw()
    except KeyboardInterrupt:
        pass
    plot.redraw(force=True)


def live_camera(camera: Camera, *, duration_s: float = 60.0) -> None:
    """Show the camera until `duration_s` has passed or the kernel is interrupted."""
    plot = LiveFigure(interval_s=0.1)
    axes = plot.axes[0]
    image = axes.imshow(camera.snapshot(), cmap="gray")
    axes.set_axis_off()
    axes.set_title("Camera" + _simulated_label(camera))
    started = time.monotonic()
    try:
        while time.monotonic() - started < duration_s:
            frame = camera.snapshot()
            image.set_data(frame)
            image.set_clim(frame.min(), frame.max())
            plot.redraw()
    except KeyboardInterrupt:
        pass
    plot.redraw(force=True)


def _simulated_label(device: LockIn | Camera) -> str:
    return " (simulated)" if device.describe()["simulated"] else ""
