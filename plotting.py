"""Plots for the notebook and their look.

Every plot takes its look from STYLE (fonts and colors) and TICKS (how many labelled ticks).
Live plots are drawn in a thread of their own, so a measurement never waits for its plot.
"""

import io
import threading
from collections.abc import Sequence

import ipywidgets as widgets
import matplotlib
import numpy as np
from IPython.display import display
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import Formatter, MaxNLocator

from alignment import AlignmentPoint, AlignmentSettings
from instruments.lockin import LockIn
from scan import ScanPoint, ScanSettings

# Colors in pairs: the dark one for markers, the light one for the line joining them
DARK = {"blue": "navy", "red": "maroon", "green": "darkgreen", "black": "black"}
LIGHT = {"blue": "cornflowerblue", "red": "tomato", "green": "palegreen", "black": "lightgray"}
AXIS_COLORS = {"x": "blue", "y": "red", "z": "green"}  # chip axes
INK, GRID = "#000000", "#e6e6e6"
# Font of all text in the plots: the first of these that is installed
FONTS = ["Consolas", "Aptos Mono", "DejaVu Sans Mono"]
STYLE = {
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


def _installed(fonts: list[str]) -> list[str]:
    """The first installed font: looking it up once per text is slow with a list of names."""
    names = {font.name for font in font_manager.fontManager.ttflist}
    return [next((font for font in fonts if font in names), "DejaVu Sans")]


def new_figure(
    columns: int = 1,
    *,
    width: float = 8,
    height: float = 4,
    width_ratios: Sequence[float] | None = None,
) -> tuple[Figure, list[Axes]]:
    """A figure in STYLE, with `columns` axes side by side."""
    with matplotlib.rc_context(STYLE | {"font.family": _installed(FONTS)}):
        figure = Figure(figsize=(width, height), layout="constrained")
        axes = list(figure.subplots(1, columns, squeeze=False, width_ratios=width_ratios)[0])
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
        self.axis.set_label_text(f"{self.name} [{self.label_prefix}{self.unit}]")

    @property
    def label_prefix(self) -> str:
        return self.PREFIXES[self.exponent]

    def __call__(self, value: float, pos: int | None = None) -> str:
        return f"{value / 10.0**self.exponent:.{self.decimals}f}"


def label_with_unit(axes: Axes, name: str, unit: str) -> None:
    """Label the y axis "name [unit]", with the prefix that suits its ticks."""
    axes.yaxis.set_major_formatter(UnitInLabel(name, unit))


def si(value: float, unit: str, digits: int = 4) -> str:
    """A value with an SI prefix: 0.000312 V -> "312.0 µV"."""
    exponent = 0 if value == 0 else min(max(3 * int(np.floor(np.log10(abs(value)) / 3)), -12), 6)
    return f"{value / 10.0**exponent:.{digits}g} {UnitInLabel.PREFIXES[exponent]}{unit}"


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
    # Light compression: a third of the time of the default, for twice the size
    figure.savefig(buffer, format="png", dpi=DPI, pil_kwargs={"compress_level": 1})
    return buffer.getvalue()


def shown_width(figure: Figure) -> int:
    """Width in pixels at which the figure is shown in the notebook."""
    return round(figure.get_figwidth() * SHOWN_DPI)


class LiveFigure:
    """A figure in the notebook, redrawn in a thread of its own.

    `redraw()` returns at once: the drawing happens while the next reading is taken, and
    requests that arrive while it draws are combined into one.
    """

    IDLE_S = 600.0  # the drawing thread ends after this long without requests

    def __init__(self, columns: int = 1, *, width: float = 8, height: float = 4, show: bool = True,
                 width_ratios: Sequence[float] | None = None) -> None:
        self.figure, self.axes = new_figure(columns, width=width, height=height, width_ratios=width_ratios)
        self.image = widgets.Image(format="png", layout=widgets.Layout(width=f"{shown_width(self.figure)}px"))
        self._lock = threading.Lock()  # one drawing at a time
        self._wanted = threading.Event()
        self._thread: threading.Thread | None = None
        if show:
            display(self.image)

    def redraw(self, *, wait: bool = False) -> None:
        """Ask for a new drawing; `wait` draws it now, in this thread."""
        if wait:
            self.image.value = self.png()
            return
        self._wanted.set()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._draw_when_asked, daemon=True)
            self._thread.start()

    def png(self) -> bytes:
        """The figure with the newest data, as PNG."""
        with self._lock:
            self._put_data()
            for axes in self.axes:
                axes.relim(visible_only=True)
                axes.autoscale_view()
            return png(self.figure)

    def _put_data(self) -> None:
        """Put the newest data into the figure: done by each kind of plot."""

    def _draw_when_asked(self) -> None:
        while self._wanted.wait(self.IDLE_S):
            self._wanted.clear()
            try:
                self.image.value = self.png()
            except Exception as error:  # a failed drawing must not stop the measurement
                print(f"Plot not drawn: {type(error).__name__}: {error}")


class ManualScanPlot(LiveFigure):
    """Signal against laser current, joined in the order of the current.

    The newest point is filled red and the one before it hollow red, so that a point taken at a
    current that was measured before is easy to find. With `second_label`, a second signal of every
    point is drawn in gray behind it, such as the signal at one height next to the 1:2:1 average.
    """

    def __init__(self, *, title: str, signal_label: str, unit: str, show: bool = True,
                 x_label: str = "Laser current [mA]", labels: tuple[str, str] | None = None) -> None:
        super().__init__(height=4.5, show=show)
        axes = self.axes[0]
        self.points: list[tuple[float, float]] = []  # current, signal; in the order measured
        self.second: list[tuple[float, float]] = []  # current, second signal
        self._second = plot_points(axes, [], [], color="black") if labels else None
        self._line = plot_points(axes, [], [])
        marker = {"linestyle": "none", "marker": "o", "markeredgecolor": DARK["red"], "zorder": 3}
        self._previous = axes.plot([], [], **marker, markersize=7, markerfacecolor="none")[0]
        self._newest = axes.plot([], [], **marker, markersize=8, markerfacecolor=LIGHT["red"])[0]
        if labels:
            self._line.set_label(labels[0])
            self._second.set_label(labels[1])
            axes.legend(handles=[self._line, self._second], loc="best")
        axes.set_xlabel(x_label)
        set_title(axes, title)
        axes.ticklabel_format(axis="x", useOffset=False)
        label_with_unit(axes, signal_label, unit)

    def add(self, current_ma: float, signal: float, second: float | None = None) -> None:
        self.points.append((current_ma, signal))
        if second is not None:
            self.second.append((current_ma, second))
        self.redraw()

    def _put_data(self) -> None:
        points = np.array(self.points[:]).reshape(-1, 2)
        order = np.argsort(points[:, 0])
        self._line.set_data(points[order, 0], points[order, 1])
        self._newest.set_data(points[-1:, 0], points[-1:, 1])
        self._previous.set_data(points[-2:-1, 0], points[-2:-1, 1])
        if self._second is not None:
            second = np.array(self.second[:]).reshape(-1, 2)
            order = np.argsort(second[:, 0])
            self._second.set_data(second[order, 0], second[order, 1])


class AlignmentPlot(LiveFigure):
    """Signal at every step of the walk: the shading says which chip axis is walked, the marker
    the direction of the step that led to the point (+ or -; o: a reading at a chosen position).
    """

    MARKERS = {1: "+", -1: "_", 0: "o"}

    def __init__(self, settings: AlignmentSettings, lockin: LockIn) -> None:
        super().__init__(width=10, height=4.5)
        axes = self.axes[0]
        self.points: list[AlignmentPoint] = []
        self._trace = axes.plot([], [], color=LIGHT["black"], linewidth=1)[0]
        self._markers = {
            (axis, direction): axes.plot(
                [], [], linestyle="none", marker=marker, markersize=9 if direction else 5,
                markeredgewidth=1.5 if direction else 1, markerfacecolor="none",
                markeredgecolor=DARK[color], color=DARK[color], zorder=3,
            )[0]
            for axis, color in AXIS_COLORS.items()
            for direction, marker in self.MARKERS.items()
        }
        self._start = axes.plot([], [], linestyle="none", marker="o", markersize=5,
                                markerfacecolor="none", markeredgecolor=DARK["black"], zorder=3)[0]
        self._spans: list = []
        axes.set_xlabel("Point")
        axes.xaxis.set_major_locator(MaxNLocator(TICKS["x"], integer=True))
        axes.xaxis.set_minor_locator(MaxNLocator(TICKS["x"] * 5, integer=True))
        set_title(axes, "Signal during the walk" + _simulated_label(lockin))
        label_with_unit(axes, SIGNAL, lockin.settings.unit)
        handles = [Patch(color=LIGHT[AXIS_COLORS[axis]], alpha=0.35, label=f"chip {axis}") for axis in settings.axes]
        handles += [
            Line2D([], [], linestyle="none", marker=self.MARKERS[d], color=DARK["black"], markerfacecolor="none", label=label)
            for d, label in ((1, "+ direction"), (-1, "- direction"), (0, "at a chosen position"))
        ]
        self.figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)

    def add(self, point: AlignmentPoint) -> None:
        self.points.append(point)
        self.redraw()

    def _put_data(self) -> None:
        points = self.points[:]
        axes = self.axes[0]
        signal = [point.reading.r for point in points]
        self._trace.set_data(range(len(points)), signal)
        for (axis, direction), line in self._markers.items():
            index = [i for i, p in enumerate(points) if p.axis == axis and p.direction == direction]
            line.set_data(index, [signal[i] for i in index])
        index = [i for i, p in enumerate(points) if p.axis is None]
        self._start.set_data(index, [signal[i] for i in index])
        for span in self._spans:
            span.remove()
        self._spans = [
            axes.axvspan(first - 0.5, last + 0.5, color=LIGHT[AXIS_COLORS[axis]], alpha=0.35, linewidth=0, zorder=0)
            for axis, first, last in _runs([point.axis for point in points])
        ]


def _runs(labels: list) -> list[tuple]:
    """(label, first index, last index) of every run of equal labels, None left out."""
    runs = []
    for index, label in enumerate(labels):
        if runs and runs[-1][0] == label and runs[-1][2] == index - 1:
            runs[-1] = (label, runs[-1][1], index)
        elif label is not None:
            runs.append((label, index, index))
    return runs


class ScanPlot(LiveFigure):
    def __init__(self, settings: ScanSettings, lockin: LockIn, sample: str) -> None:
        super().__init__()
        self.points: list[ScanPoint] = []
        axes = self.axes[0]
        self._line = plot_points(axes, [], [])
        axes.set_xlim(*sorted((settings.start_thz, settings.stop_thz)))
        axes.set_xlabel("Laser frequency [THz]")
        set_title(axes, sample + _simulated_label(lockin))
        axes.xaxis.set_major_locator(MaxNLocator(8, steps=NICE_STEPS))  # long labels: 194.960
        axes.ticklabel_format(axis="x", useOffset=False)
        label_with_unit(axes, SIGNAL, lockin.settings.unit)

    def add(self, point: ScanPoint) -> None:
        self.points.append(point)
        self.redraw()

    def _put_data(self) -> None:
        points = self.points[:]
        self._line.set_data([p.frequency_thz for p in points], [p.r for p in points])


class SignalPlot(LiveFigure):
    """Signal over time (left) and its distribution (right) within a range of time.

    The range is shaded on the left; its mean is the dark line and mean ± std the band.
    """

    MANY = 1000  # above this many points, no markers

    def __init__(self, unit: str, *, title: str = "", show: bool = True) -> None:
        super().__init__(2, width=10, height=4.5, show=show, width_ratios=(3, 1))
        trace_axes, histogram_axes = self.axes
        self.unit, self.title = unit, title
        self.time_s: list[float] = []
        self.signal: list[float] = []
        self.range_s: tuple[float, float] | None = None  # None: the last `window_s`
        self.window_s = 60.0
        self._line = plot_points(trace_axes, [], [])
        self._selected = trace_axes.axvspan(0, 0, color=LIGHT["black"], alpha=0.3, linewidth=0, zorder=0)
        self._bands = [axes.axhspan(0, 0, color=LIGHT["red"], alpha=0.25, linewidth=0, zorder=1) for axes in self.axes]
        self._means = [axes.axhline(0, color=DARK["red"], linewidth=1, zorder=2) for axes in self.axes]
        self._histogram = histogram_axes.stairs([0], [0, 1], orientation="horizontal", fill=True,
                                                color=LIGHT["blue"], edgecolor=DARK["blue"])
        histogram_axes.sharey(trace_axes)
        histogram_axes.tick_params(labelleft=False)
        histogram_axes.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        histogram_axes.set_xlabel("Count")
        trace_axes.set_xlabel("Time [s]")
        label_with_unit(trace_axes, SIGNAL, unit)

    def add(self, time_s: float, signal: float) -> None:
        self.time_s.append(time_s)
        self.signal.append(signal)
        self.redraw()

    def selection(self) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        """Times, signals and range of the selected points."""
        count = min(len(self.time_s), len(self.signal))
        time_s, signal = np.array(self.time_s[:count]), np.array(self.signal[:count])
        if self.range_s is None:
            end = time_s[-1] if count else 0.0
            span = (end - self.window_s, end)
        else:
            span = self.range_s
        chosen = (time_s >= span[0]) & (time_s <= span[1])
        return time_s[chosen], signal[chosen], span

    def _put_data(self) -> None:
        trace_axes, histogram_axes = self.axes
        count = min(len(self.time_s), len(self.signal))
        time_s, signal = np.array(self.time_s[:count]), np.array(self.signal[:count])
        _, chosen, span = self.selection()
        live = self.range_s is None
        shown = time_s >= span[0] if live else np.ones(count, bool)
        self._line.set_data(time_s[shown], signal[shown])
        self._line.set_marker("" if shown.sum() > self.MANY else ".")
        self._selected.set_visible(not live)
        self._selected.set_x(span[0])
        self._selected.set_width(span[1] - span[0])
        if len(chosen) == 0:
            return
        mean, std = float(chosen.mean()), float(chosen.std(ddof=1)) if len(chosen) > 1 else 0.0
        for band, line in zip(self._bands, self._means):
            band.set_y(mean - std)
            band.set_height(2 * std)
            line.set_ydata([mean, mean])
        counts, edges = np.histogram(chosen, bins=max(5, min(40, len(chosen) // 5)))
        self._histogram.set_data(counts, edges)
        where = f"last {self.window_s:g} s" if live else f"{span[0]:g}-{span[1]:g} s"
        set_title(histogram_axes, f"{where}, n = {len(chosen)}")
        set_title(
            trace_axes,
            (self.title + "\n" if self.title else "")
            + f"mean {si(mean, self.unit)}, std {si(std, self.unit, 3)} ({std / mean:.1%})"
            if mean else self.title,
        )


def _simulated_label(device: LockIn) -> str:
    return " (simulated)" if device.describe()["simulated"] else ""
