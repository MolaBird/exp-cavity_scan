"""Signal optimization: climb one axis at a time until no axis improves the signal."""

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from instruments.lockin import LockIn, Reading
from instruments.stage import Axis, Position, Stage

Window = dict[Axis, tuple[float, float]]


@dataclass(frozen=True)
class AlignmentSettings:
    """The walk stays within half a coupler size of the start on each axis, z included."""

    coupler_size_um: float = 8.0
    axes: tuple[Axis, ...] = ("x", "y", "z")  # in the order they are optimized
    steps_um: tuple[float, ...] = (0.5, 0.25)  # the next step is used once no axis improves
    min_gain: float = 0.01  # relative; an axis that gains less counts as not improved
    average_time_s: float = 0.1

    def __post_init__(self) -> None:
        if not self.axes or not self.steps_um:
            raise ValueError("Give at least one axis and one step")
        if min(self.coupler_size_um, *self.steps_um, self.min_gain, self.average_time_s) <= 0:
            raise ValueError("Sizes, steps, times and min_gain must be positive")


@dataclass(frozen=True)
class AlignmentPoint:
    position: Position
    reading: Reading
    axis: Axis | None = None  # the axis being optimized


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
            f"x, y, z = {', '.join(f'{p:.2f}' for p in end.position)} um "
            f"({len(self.history)} points)"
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

    def measure(position: Position, axis: Axis | None = None) -> AlignmentPoint:
        stage.move_to(position)
        reading = lockin.read(settings.average_time_s, settle=True)
        point = AlignmentPoint(position, reading, axis)
        history.append(point)
        on_point(point)
        return point

    start = stage.position
    window = _walk_window(start, stage.travel, settings)
    initial = best = measure(_clip(start, window))

    def climb(axis: Axis, step: float) -> None:
        """Step away from the best position while R rises; try the other way if it never does."""
        nonlocal best
        center = best
        for signed_step in (step, -step):
            for count in itertools.count(1):
                value = getattr(center.position, axis) + count * signed_step
                if not window[axis][0] <= value <= window[axis][1]:
                    break
                point = measure(center.position._replace(**{axis: value}), axis)
                if point.reading.r <= best.reading.r:
                    break
                best = point
            if best is not center:
                return

    try:
        for step in settings.steps_um:
            settled = 0  # axes in a row that are at their optimum
            for axis in itertools.cycle(settings.axes):
                before = best.reading.r
                climb(axis, step)
                improved = best.reading.r > before * (1 + settings.min_gain)
                settled = 1 if improved else settled + 1
                if settled >= len(settings.axes):
                    break
    except KeyboardInterrupt:
        print("Alignment interrupted: returning to the best position")
        best = max(history, key=lambda point: point.reading.r)

    stage.move_to(best.position)
    final = AlignmentPoint(best.position, lockin.read(settings.average_time_s, settle=True))
    edge_axes = _edge_axes(best.position, window, min(settings.steps_um))
    return AlignmentResult(initial, final, history, edge_axes)


def _walk_window(start: Position, travel: Position, settings: AlignmentSettings) -> Window:
    half = settings.coupler_size_um / 2
    return {
        axis: (
            max(0.0, getattr(start, axis) - half),
            min(getattr(travel, axis), getattr(start, axis) + half),
        )
        for axis in settings.axes
    }


def _clip(position: Position, window: Window) -> Position:
    clipped = {a: float(np.clip(getattr(position, a), *limits)) for a, limits in window.items()}
    return position._replace(**clipped)


def _edge_axes(position: Position, window: Window, step: float) -> tuple[Axis, ...]:
    """Axes on which the next step would leave the window."""
    return tuple(
        axis
        for axis, (low, high) in window.items()
        if min(getattr(position, axis) - low, high - getattr(position, axis)) < step
    )
