"""Signal optimization: raster over the grating coupler, then refine with line scans."""

import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from instruments.lockin import LockIn, Reading
from instruments.stage import Axis, Position, Stage

Window = dict[Axis, tuple[float, float]]


@dataclass(frozen=True)
class AlignmentSettings:
    """The walk stays within half a coupler size of the start on each axis.

    z is not walked by default, since it can drive the optics into the chip.
    Add it to `line_axes` once that direction is known to be safe.
    """

    coupler_size_um: float = 8.0
    raster_axes: tuple[Axis, Axis] = ("x", "y")
    raster_step_um: float = 1.0
    line_axes: tuple[Axis, ...] = ("x", "y")
    line_points: int = 9
    rounds: int = 3  # the line length halves every round
    average_time_s: float = 0.1

    def __post_init__(self) -> None:
        if self.coupler_size_um <= 0 or self.raster_step_um <= 0 or self.average_time_s <= 0:
            raise ValueError("Sizes, steps and times must be positive")
        if self.line_points < 3:
            raise ValueError("line_points must be at least 3")


@dataclass(frozen=True)
class AlignmentPoint:
    position: Position
    reading: Reading


@dataclass(frozen=True)
class AlignmentResult:
    initial: AlignmentPoint
    final: AlignmentPoint
    history: list[AlignmentPoint]
    edge_axes: tuple[Axis, ...]  # axes whose optimum is at the edge of the window

    def __str__(self) -> str:
        start, end = self.initial, self.final
        text = (
            f"R: {start.reading.r:.4g} -> {end.reading.r:.4g} at "
            f"x, y, z = {', '.join(f'{p:.2f}' for p in end.position)} um"
        )
        if self.edge_axes:
            text += f"\nOptimum at the window edge in {', '.join(self.edge_axes)}: run again"
        return text


def align(
    stage: Stage,
    lockin: LockIn,
    settings: AlignmentSettings = AlignmentSettings(),
    on_point: Callable[[AlignmentPoint], None] = lambda point: None,
) -> AlignmentResult:
    """Maximize R and leave the stage at the best position.

    Interrupting the kernel ends the walk early, also at the best position.
    """
    history: list[AlignmentPoint] = []

    def measure(position: Position) -> AlignmentPoint:
        stage.move_to(position)
        point = AlignmentPoint(position, lockin.read(settings.average_time_s, settle=True))
        history.append(point)
        on_point(point)
        return point

    def best() -> AlignmentPoint:
        return max(history, key=lambda point: point.reading.r)

    start = stage.position
    window = _walk_window(start, stage.travel, settings)
    initial = measure(_clip(start, window))
    try:
        for position in _raster(initial.position, window, settings):
            measure(position)
        for round_index in range(settings.rounds):
            half_length = settings.coupler_size_um / 4 / 2**round_index
            for axis in settings.line_axes:
                center = best().position
                low, high = window[axis]
                values = np.linspace(
                    max(low, getattr(center, axis) - half_length),
                    min(high, getattr(center, axis) + half_length),
                    settings.line_points,
                )
                line = [measure(center._replace(**{axis: float(v)})) for v in values]
                peak = peak_position(values, [point.reading.r for point in line])
                measure(center._replace(**{axis: peak}))
    except KeyboardInterrupt:
        print("Alignment interrupted: returning to the best position")

    target = best().position
    stage.move_to(target)
    final = AlignmentPoint(target, lockin.read(settings.average_time_s, settle=True))
    return AlignmentResult(initial, final, history, _edge_axes(target, window, settings))


def peak_position(positions: Sequence[float], signal: Sequence[float]) -> float:
    """Vertex of a parabola through the upper half of a line scan.

    Falls back to the highest point if the data has no maximum inside the line.
    """
    x, y = np.asarray(positions, float), np.asarray(signal, float)
    highest = float(x[np.argmax(y)])
    upper = y >= (y.min() + y.max()) / 2
    if np.count_nonzero(upper) < 3:
        return highest
    a, b, _ = np.polyfit(x[upper] - highest, y[upper], 2)
    if a >= 0:
        return highest
    return float(np.clip(highest - b / (2 * a), x.min(), x.max()))


def _walk_window(start: Position, travel: Position, settings: AlignmentSettings) -> Window:
    half = settings.coupler_size_um / 2
    axes = dict.fromkeys((*settings.raster_axes, *settings.line_axes))
    return {
        axis: (
            max(0.0, getattr(start, axis) - half),
            min(getattr(travel, axis), getattr(start, axis) + half),
        )
        for axis in axes
    }


def _clip(position: Position, window: Window) -> Position:
    clipped = {a: float(np.clip(getattr(position, a), *limits)) for a, limits in window.items()}
    return position._replace(**clipped)


def _raster(
    center: Position, window: Window, settings: AlignmentSettings
) -> Iterator[Position]:
    """Serpentine grid, which avoids long return moves."""
    fast, slow = settings.raster_axes
    grids = [_grid(*window[axis], settings.raster_step_um) for axis in (fast, slow)]
    for slow_value, direction in zip(grids[1], itertools.cycle((1, -1))):
        for fast_value in grids[0][::direction]:
            yield center._replace(**{fast: float(fast_value), slow: float(slow_value)})


def _grid(low: float, high: float, step: float) -> np.ndarray:
    return np.linspace(low, high, max(2, round((high - low) / step) + 1))


def _edge_axes(
    position: Position, window: Window, settings: AlignmentSettings
) -> tuple[Axis, ...]:
    margin = settings.coupler_size_um / 100
    return tuple(
        axis
        for axis, (low, high) in window.items()
        if min(getattr(position, axis) - low, high - getattr(position, axis)) < margin
    )
