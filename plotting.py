"""Plots for the notebook and their look. They work with any matplotlib backend.

Every plot takes its look from STYLE (fonts and colors) and TICKS (how many labelled ticks).
"""

import io
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
from IPython.display import Image, display
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter, Formatter, MaxNLocator

from alignment import AlignmentPoint, AlignmentSettings
from instruments.camera import Camera
from instruments.lockin import LockIn
from scan import ScanPoint, ScanSettings

# Colors in pairs: the dark one for markers, the light one for the line joining them
DARK = {"blue": "navy", "red": "maroon", "green": "darkgreen", "black": "black"}
LIGHT = {"blue": "cornflowerblue", "red": "tomato", "green": "palegreen", "black": "lightgray"}
AXIS_COLORS = {"x": "blue", "y": "red", "z": "green"}
INK, GRID = "#000000", "#e6e6e6"
# Font of all text in the plots: the first of these that is installed
FONTS = ["Consolas", "Aptos Mono", "DejaVu Sans Mono"]
STYLE = {
    "font.family": FONTS,
    "figure.facecolor": "white",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.titlesize": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": INK,
    "ytick.color": INK,
    "lines.linewidth": 2,
}
SIGNAL = "Lock-in signal R"  # name of the lock-in signal on the axes
TICKS = {"x": 20, "y": 12}  # most labelled ticks along each axis of a full-width plot
NICE_STEPS = (1, 2, 2.5, 5, 10)  # tick spacings, times a power of ten
DPI = 150  # images are drawn at this resolution...
SHOWN_DPI = 100  # ...and shown at this many pixels per inch of figure


def new_figure(
    columns: int = 1, *, width: float = 8, height: float = 4
) -> tuple[Figure, list[Axes]]:
    """A figure in STYLE, with `columns` axes side by side."""
    with matplotlib.rc_context(STYLE):
        figure = Figure(figsize=(width, height), layout="constrained")
        axes = list(figure.subplots(1, columns, squeeze=False)[0])
    for each in axes:
        each.xaxis.set_major_locator(MaxNLocator(TICKS["x"] // columns, steps=NICE_STEPS))
        each.yaxis.set_major_locator(MaxNLocator(TICKS["y"], steps=NICE_STEPS))
        each.minorticks_on()
        each.grid(which="major", linestyle="-", linewidth=0.8, color=GRID)
        each.grid(which="minor", linestyle=":", linewidth=0.5, color=GRID, alpha=0.7)
    return figure, axes


class UnitInLabel(Formatter):
    """Plain numbers on the ticks; the SI prefix and unit go into the axis label: "Lock-in signal R [µV]"."""

    PREFIXES = {-12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M"}

    def __init__(self, name: str, unit: str) -> None:
        self.name, self.unit = name, unit
        self.exponent, self.decimals = 0, 0

    def set_locs(self, locs: Sequence[float]) -> None:
        super().set_locs(locs)
        largest = max((abs(value) for value in locs), default=0.0)
        if largest > 0:
            self.exponent = min(max(3 * int(np.floor(np.log10(largest) / 3)), -12), 6)
        scaled = np.asarray(locs, dtype=float) / 10.0**self.exponent
        # fewest decimals that show every tick exactly, such as 312.5
        self.decimals = next(
            (d for d in range(6) if np.allclose(np.round(scaled, d), scaled, rtol=0, atol=1e-9)), 6
        )
        self.axis.set_label_text(f"{self.name} [{self.PREFIXES[self.exponent]}{self.unit}]")

    def __call__(self, value: float, pos: int | None = None) -> str:
        return f"{value / 10.0**self.exponent:.{self.decimals}f}"


def label_with_unit(axes: Axes, name: str, unit: str) -> None:
    """Label the y axis "name [unit]", with the prefix that suits its ticks."""
    axes.yaxis.set_major_formatter(UnitInLabel(name, unit))


def plot_points(
    axes: Axes, x: Sequence[float], y: Sequence[float], color: str = "blue", *, joined: bool = True
) -> Line2D:
    """Hollow markers in the dark `color`, joined by a thin line in the light one."""
    return axes.plot(
        x,
        y,
        color=LIGHT[color],
        linestyle="-" if joined else "none",
        linewidth=1,
        marker=".",
        markersize=6,
        markerfacecolor="none",
        markeredgecolor=DARK[color],
    )[0]


def set_title(axes: Axes, text: str) -> None:
    """Title in the size of STYLE, which `axes.set_title` alone would not use."""
    axes.set_title(text, fontsize=STYLE["axes.titlesize"], wrap=True)


def png(figure: Figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI)
    return buffer.getvalue()


def shown_width(figure: Figure) -> int:
    """Width in pixels at which the figure is shown in the notebook."""
    return round(figure.get_figwidth() * SHOWN_DPI)


def manual_scan_figure(
    current_ma: Sequence[float],
    signal: Sequence[float],
    *,
    title: str,
    signal_label: str,
    unit: str,
) -> Figure:
    """Signal against laser current, joined in the order of the current."""
    figure, (axes,) = new_figure(height=4.5)
    order = np.argsort(current_ma)
    plot_points(axes, np.asarray(current_ma)[order], np.asarray(signal)[order])
    axes.set_xlabel("Laser current [mA]")
    set_title(axes, title)
    axes.ticklabel_format(axis="x", useOffset=False)
    label_with_unit(axes, signal_label, unit)
    return figure


class LiveFigure:
    """Figure that redraws in place, at most once per `interval_s`."""

    def __init__(self, columns: int = 1, *, interval_s: float = 0.3, width: float = 8) -> None:
        self.figure, self.axes = new_figure(columns, width=width)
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
        return Image(png(self.figure), width=shown_width(self.figure))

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
            axis: plot_points(axis_axes, [], [], AXIS_COLORS[axis], joined=False)
            for axis in settings.axes
        }
        for axis, line in self._lines.items():
            line.set(label=axis, markersize=8)
        axis_axes.set_xlabel("Offset from the start [µm]")
        set_title(axis_axes, "Signal along each axis" + _simulated_label(lockin))
        axis_axes.legend(loc="lower left")
        self._trace = plot_points(trace_axes, [], [], color='black')
        trace_axes.set_xlabel("Step")
        set_title(trace_axes, "Signal during the walk")
        trace_axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        trace_axes.xaxis.set_minor_locator(MaxNLocator(integer=True, nbins=50))
        for axes in self.axes:
            label_with_unit(axes, SIGNAL, lockin.settings.unit)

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
        self._line = plot_points(axes, [], [])
        axes.set_xlim(*sorted((settings.start_thz, settings.stop_thz)))
        axes.set_xlabel("Laser frequency [THz]")
        set_title(axes, sample + _simulated_label(lockin))
        axes.xaxis.set_major_locator(MaxNLocator(8, steps=NICE_STEPS))  # long labels: 194.960
        axes.ticklabel_format(axis="x", useOffset=False)
        label_with_unit(axes, SIGNAL, lockin.settings.unit)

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
    line = plot_points(axes, [], [])
    axes.set_xlabel("Time [s]")
    label_with_unit(axes, SIGNAL, lockin.settings.unit)
    samples: deque[tuple[float, float]] = deque(maxlen=history)
    started = time.monotonic()
    try:
        while (elapsed := time.monotonic() - started) < duration_s:
            reading = lockin.read(average_time_s)
            samples.append((elapsed, reading.r))
            line.set_data(*zip(*samples))
            set_title(
                axes,
                f"R = {EngFormatter(lockin.settings.unit, places=2)(reading.r)}, "
                f"phase = {reading.phase_deg:.1f}°, reference = {reading.reference_hz:.1f} Hz"
                + (", INPUT OVERLOAD" if reading.overload else "")
                + _simulated_label(lockin),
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
    set_title(axes, "Camera" + _simulated_label(camera))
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
