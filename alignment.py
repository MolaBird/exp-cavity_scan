"""Signal optimization, done the way it is done by hand: walk one axis while the signal rises, stop
once it has clearly passed its peak, settle on the peak, then walk the next axis (y, x, z, y, ...).

Axes are named in chip coordinates: x along the nanobeam, y across it, z the growth direction.
A difference counts only if it is larger than the noise, which is measured at the start.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from instruments.lockin import LockIn, Reading
from instruments.stage import Axis, Position, Stage

CHIP_TO_STAGE: dict[Axis, Axis] = {"x": "y", "y": "z", "z": "x"}  # chip axis -> stage axis


def chip_position(position: Position) -> Position:
    """Stage coordinates as chip coordinates."""
    return Position(**{chip: getattr(position, stage) for chip, stage in CHIP_TO_STAGE.items()})


@dataclass(frozen=True)
class AlignmentSettings:
    coupler_size_um: float = 8.0  # the walk stays within half of this around the start, per axis
    axes: tuple[Axis, ...] = ("y", "x", "z")  # chip axes, in the order they are walked
    steps_um: tuple[float, ...] = (0.2,)  # more sizes, such as (0.4, 0.2): each once the last gains nothing
    z_step_factor: float = 2.0  # steps along z (focus) are this much larger
    min_gain: float = 0.02  # relative; smaller changes do not count, nor do changes within the noise
    patience: int = 2  # points in a row below the best before a walk stops
    max_rounds: int = 6  # rounds of all axes per step size, at most
    average_time_s: float = 0.3

    def __post_init__(self) -> None:
        if not self.axes or not self.steps_um or set(self.axes) - set(CHIP_TO_STAGE):
            raise ValueError("Give at least one step and chip axes among x, y, z")
        numbers = (self.coupler_size_um, *self.steps_um, self.z_step_factor, self.average_time_s)
        if min(numbers) <= 0 or self.min_gain < 0 or self.patience < 1 or self.max_rounds < 1:
            raise ValueError("Sizes, steps and times must be positive, patience and rounds at least 1")

    def step_um(self, axis: Axis, step: float) -> float:
        return step * (self.z_step_factor if axis == "z" else 1.0)


@dataclass(frozen=True)
class AlignmentPoint:
    position: Position  # stage coordinates
    reading: Reading
    axis: Axis | None = None  # chip axis being walked
    direction: int = 0  # +1 or -1: the step that led here; 0: a reading at a chosen position


@dataclass(frozen=True)
class AlignmentResult:
    initial_r: float  # average of three readings at the start
    final_r: float  # average of three readings where the stage was left
    history: list[AlignmentPoint]
    noise: float  # spread of the readings at the start
    edge_axes: tuple[Axis, ...]  # chip axes whose optimum is at the edge of the window
    returned_to_start: bool = False  # the signal ended lower than at the start

    @property
    def position(self) -> Position:
        """Where the stage was left, in stage coordinates."""
        return self.history[-1].position

    def __str__(self) -> str:
        chip = chip_position(self.position)
        text = (
            f"R: {self.initial_r:.4g} -> {self.final_r:.4g} ({self.final_r / self.initial_r - 1:+.0%}) "
            f"at chip x, y, z = {', '.join(f'{p:.2f}' for p in chip)} um ({len(self.history)} points)"
        )
        if self.returned_to_start:
            text += "\nThe signal ended lower than at the start: back at the start position"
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

    Interrupting the kernel ends the walk early, at the best position seen.
    """
    history: list[AlignmentPoint] = []

    def measure(position: Position, axis: Axis | None = None, direction: int = 0) -> AlignmentPoint:
        stage.move_to(position)
        reading = lockin.read(settings.average_time_s, settle=True)
        point = AlignmentPoint(position, reading, axis, direction)
        history.append(point)
        on_point(point)
        return point

    start = stage.position
    window = _walk_window(start, stage.travel, settings)
    initial = measure(_clip(start, window))
    repeats = [initial.reading.r] + [measure(initial.position).reading.r for _ in range(2)]
    noise = float(np.std(repeats, ddof=1))
    current = initial  # at the best position so far

    def walk(axis: Axis, step: float) -> bool:
        """Walk one axis from the current position; True if the signal rose by min_gain."""
        nonlocal current
        base = current
        line = [base]  # every point on this line, for the fit
        tips: dict[int, AlignmentPoint] = {}  # one step to each side
        for sign in (1, -1):
            position = _shift(base.position, axis, sign * step)
            if _inside(position, window):
                tips[sign] = measure(position, axis, sign)
                line.append(tips[sign])
        if not tips:
            return False
        def go_on(direction: int, tip: AlignmentPoint) -> None:
            """Step on from `tip` until the fitted top is `patience` steps behind."""
            while True:
                top = _fit_top(line, axis)
                if top is not None and (top - _coordinate(tip, axis)) * direction <= -settings.patience * step:
                    return
                position = _shift(tip.position, axis, direction * step)
                if not _inside(position, window):
                    return
                tip = measure(position, axis, direction)
                line.append(tip)

        direction = max(tips, key=lambda sign: tips[sign].reading.r)
        go_on(direction, tips[direction])
        # Noise can send the first steps the wrong way: turn back if the top lies behind the start
        if -direction in tips and (_top_or_best(line, axis) - _coordinate(tips[-direction], axis)) * direction <= 0:
            go_on(-direction, tips[-direction])
        peak, gain = _peak(line, axis, base)
        # A fit of n readings can be off by about noise / sqrt(n): such gains do not count
        if gain <= max(settings.min_gain, 2 * noise / initial.reading.r / np.sqrt(len(line))):
            return False  # stay: the peak along this axis is where the walk started
        current = measure(_clip(peak, window), axis)
        return True

    try:
        for step in settings.steps_um:
            for _ in range(settings.max_rounds):
                gains = [walk(axis, settings.step_um(axis, step)) for axis in settings.axes]
                if not any(gains):
                    break
    except KeyboardInterrupt:
        print("Alignment interrupted: going to the best position seen")
        current = max(history, key=lambda point: point.reading.r)

    # Compare averages of three readings, not two single ones
    initial_r = float(np.mean(repeats))
    final_r = float(np.mean([measure(current.position).reading.r for _ in range(3)]))
    returned = final_r < initial_r - max(settings.min_gain * initial_r, 2 * noise / np.sqrt(3))
    if returned:
        final_r = float(np.mean([measure(initial.position).reading.r for _ in range(3)]))
    steps = {axis: settings.step_um(axis, min(settings.steps_um)) for axis in settings.axes}
    edge_axes = _edge_axes(history[-1].position, window, steps)
    return AlignmentResult(initial_r, final_r, history, noise, edge_axes, returned)


Window = dict[Axis, tuple[float, float]]  # stage axis -> lowest and highest position


def _walk_window(start: Position, travel: Position, settings: AlignmentSettings) -> Window:
    half = settings.coupler_size_um / 2
    window = {}
    for chip_axis in settings.axes:
        axis = CHIP_TO_STAGE[chip_axis]
        center, limit = getattr(start, axis), getattr(travel, axis)
        window[axis] = (max(0.0, center - half), min(limit, center + half))
    return window


def _shift(position: Position, chip_axis: Axis, distance: float) -> Position:
    axis = CHIP_TO_STAGE[chip_axis]
    return position._replace(**{axis: getattr(position, axis) + distance})


def _inside(position: Position, window: Window) -> bool:
    return all(low - 1e-9 <= getattr(position, axis) <= high + 1e-9 for axis, (low, high) in window.items())


def _clip(position: Position, window: Window) -> Position:
    clipped = {axis: float(np.clip(getattr(position, axis), *limits)) for axis, limits in window.items()}
    return position._replace(**clipped)


def _coordinate(point: AlignmentPoint, chip_axis: Axis) -> float:
    return getattr(point.position, CHIP_TO_STAGE[chip_axis])


def _fit_top(line: list[AlignmentPoint], chip_axis: Axis) -> float | None:
    """Top of a parabola fitted to log R along the axis, or None if the fit has no top.

    The coupling falls off as a Gaussian, whose logarithm is a parabola: fitting every point of
    the line averages out the noise of single readings.
    """
    coordinates = [_coordinate(point, chip_axis) for point in line]
    if len(set(coordinates)) < 3:
        return None
    logs = np.log([max(point.reading.r, 1e-15) for point in line])
    curve = np.polyfit(coordinates, logs, 2)
    return float(-curve[1] / (2 * curve[0])) if curve[0] < 0 else None


def _top_or_best(line: list[AlignmentPoint], chip_axis: Axis) -> float:
    """The fitted top, or without one the coordinate of the highest reading."""
    top = _fit_top(line, chip_axis)
    if top is not None:
        return top
    return _coordinate(max(line, key=lambda point: point.reading.r), chip_axis)


def _peak(line: list[AlignmentPoint], chip_axis: Axis, base: AlignmentPoint) -> tuple[Position, float]:
    """The best position along the line, within the points measured, and its gain over `base`."""
    coordinates = np.array([_coordinate(point, chip_axis) for point in line])
    logs = np.log([max(point.reading.r, 1e-15) for point in line])
    top = _fit_top(line, chip_axis)
    if top is None:  # no top: the highest reading
        best = line[int(np.argmax(logs))]
        return best.position, best.reading.r / base.reading.r - 1
    top = float(np.clip(top, coordinates.min(), coordinates.max()))
    curve = np.polyfit(coordinates, logs, 2)
    gain = float(np.exp(np.polyval(curve, top) - np.polyval(curve, _coordinate(base, chip_axis))) - 1)
    return base.position._replace(**{CHIP_TO_STAGE[chip_axis]: top}), gain


def _edge_axes(position: Position, window: Window, steps: dict[Axis, float]) -> tuple[Axis, ...]:
    """Chip axes on which the next step would leave the window."""
    edges = []
    for chip_axis, step in steps.items():
        axis = CHIP_TO_STAGE[chip_axis]
        low, high = window[axis]
        if min(getattr(position, axis) - low, high - getattr(position, axis)) < step:
            edges.append(chip_axis)
    return tuple(edges)
