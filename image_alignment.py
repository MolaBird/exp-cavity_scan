"""Test phase: align a device that gives no signal, such as a high-Q cavity off resonance, by its
camera image. Uses the core modules, changes none.

With the LED off the camera shows every beam as a spot of light scattered by the chip. The spots
stay where they are in the image while the chip moves under the beams; what changes is the fine
pattern inside each spot. Devices with the same couplers show the same pattern when they sit under
the beams alike (1 Jan 2027: 0.93-0.96 between two devices, 0.77 at the best wrong position).

So the image of an aligned waveguide device is kept as the reference: a camera image taken by
`take_reference`, or a screenshot of the ThorCam view. On the cavity device, `align_to_image`
moves the chip until the patterns match best.

The match of two spots is the correlation of their fine patterns (1: the same), the highest over
small displacements of one against the other, so it does not matter where a spot sits in either
image. A walk as in `align` fails on it: its peak is 0.3 um wide in x and y, with side maxima one
grating period away, and away from the peak it says little. So every axis is scanned across the
whole window, and the focus is first set by the size of the spots, which does not need x and y.
The spots have the size of the reference's on either side of the beams' focus: both are tried.

Only one program can hold the camera: ThorCam must not have it open during a call. Each call
opens the camera and releases it again.
"""

import io
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ipywidgets as widgets
import numpy as np
from IPython.display import Image, display
from matplotlib.patches import Rectangle
from PIL import Image as Picture
from PIL import ImageDraw
from PIL.PngImagePlugin import PngInfo

from alignment import CHIP_TO_STAGE, chip_position
from instruments.camera import Camera, ThorCamera
from instruments.stage import Axis, Position, Stage
from plotting import AXIS_COLORS, DARK, LIGHT, LiveFigure, new_figure, plot_points, png, set_title, shown_width

BOX_PX = 240  # side of the square around each spot that is compared [camera pixels]
FINE_PX = (1.5, 10.0)  # the fine pattern: what is left between these two blurs, without noise and without the spot's outline
REACH_PX = 16  # largest displacement tried when two spots are compared
SPOT_BLUR_PX, SPOT_LEVEL, SPOT_APART_PX = 15.0, 0.25, 150  # a spot: a blob this bright against the brightest, this far from the others
MAX_SPOTS = 4
SIZE_BLUR_PX, SIZE_LEVEL = 8.0, 0.1  # the size of a spot: of its light smoothed by this, above this part of its peak
SAME_SIZE = 0.9  # spots count as large as the reference's from this agreement on
SATURATED = 0.001  # this part of a spot's pixels at the camera's highest value spoils the comparison
RASTER_UM = 1.5  # the grid of x and y reaches this far in y: further off, the focus found by the size of the spots is wrong anyway
SHOWN_PX = 160  # part of each box that is shown during the search, around its centre


@dataclass(frozen=True)
class ImageSettings:
    window_um: float = 6.0  # every axis is searched within +/- half of this around the start
    axes: tuple[Axis, ...] = ("z", "x", "y")  # chip axes, in the order they are scanned: focus first
    steps_um: tuple[float, ...] = (0.25, 0.1)  # the first across the window, each later one across 4 steps of the one before
    z_step_factor: float = 2.0  # steps along z (focus) are this much larger
    max_scans: int = 9  # scans per step size, at most
    good_match: float = 0.8  # below this the position counts as not found. 1 Jan 2027, two devices: 0.93-0.96 when right, at most 0.77 when wrong
    frames: int = 2  # camera images averaged at every position
    exposure_ms: float | None = None  # None: that of the reference, or 10 ms if it does not say
    gain_db: float | None = None  # None: that of the reference, or 0 dB

    def __post_init__(self) -> None:
        if not self.axes or not self.steps_um or set(self.axes) - set(CHIP_TO_STAGE):
            raise ValueError("Give at least one step and chip axes among x, y, z")
        if min(self.window_um, *self.steps_um, self.z_step_factor) <= 0 or min(self.max_scans, self.frames) < 1:
            raise ValueError("Window, steps and factor must be positive, scans and frames at least 1")
        if not 0 <= self.good_match <= 1:
            raise ValueError("good_match is a correlation: between 0 and 1")

    def step_um(self, axis: Axis, step: float) -> float:
        return step * (self.z_step_factor if axis == "z" else 1.0)


@dataclass(frozen=True)
class Reference:
    image: np.ndarray  # (height, width), as the camera gives it
    exposure_ms: float | None = None  # None: the file does not say
    gain_db: float | None = None
    thorcam_view: bool = False  # from a picture of the ThorCam window: magnified by an unknown factor


@dataclass(frozen=True)
class Look:
    """One look at the camera image, against the reference."""

    match: float  # of the fine patterns, mean over the spots: 1 for the same
    size: float  # agreement of the size of the spots: 1 for the same, 0.5 for twice or half as large


@dataclass(frozen=True)
class LineScan:
    axis: Axis
    step_um: float
    coordinates: np.ndarray  # chip coordinate along `axis` [um]
    matches: np.ndarray  # or the agreement in size, for kind "size"
    top: float  # coordinate of the highest value: where the stage went, unless the scan is a row of a raster
    kind: str = "match"  # "match": of the patterns; "size": of the spots, which sets the focus; "raster": a row of the grid


@dataclass(frozen=True)
class ImageAlignment:
    initial_match: float
    final_match: float  # where the stage was left
    position: Position  # where the stage was left, in stage coordinates
    scans: list[LineScan]
    found: bool = True  # False: no position matched well enough, the stage is back at the start
    best_match: float = 0.0  # of the search, also when that was not good enough
    edge_axes: tuple[Axis, ...] = ()  # chip axes whose best match is at the edge of the window
    saturated: bool = False
    stopped: bool = False  # by the stop button

    def __str__(self) -> str:
        chip, points = chip_position(self.position), sum(len(scan.matches) for scan in self.scans)
        where = f"chip x, y, z = {', '.join(f'{p:.2f}' for p in chip)} um ({points} points)"
        if self.found:
            text = f"Match with the reference: {self.initial_match:.2f} -> {self.final_match:.2f} at {where}"
        else:
            text = (
                f"No position matches the reference: the best match was {self.best_match:.2f}, and a wrong "
                f"position can reach that.\nBack at the start, {where}: align roughly by hand and run again"
            )
        if self.stopped:
            text += "\nStopped before the end"
        if self.found and self.edge_axes:
            text += f"\nBest match at the window edge in {', '.join(self.edge_axes)}: run again"
        if self.saturated:
            text += "\nThe camera image was saturated at some positions: use a shorter exposure_ms"
        return text


# --- Reference -------------------------------------------------------------------------------------


def take_reference(
    stage: Stage,
    path: str | Path,
    *,
    exposure_ms: float = 10.0,
    gain_db: float = 0.0,
    frames: int = 8,
    camera: Camera | None = None,
) -> Reference:
    """Keep the camera image of the aligned device in `path` (PNG), with its exposure and gain.

    `stage` tells whether this is a simulation, and its position is noted in the file.
    """
    with opened(stage, camera, exposure_ms, gain_db) as camera:
        image = np.mean([camera.snapshot() for _ in range(frames)], axis=0)
        saturated = image >= camera.max_value
    note = PngInfo()
    note.add_text("exposure_ms", repr(float(exposure_ms)))
    note.add_text("gain_db", repr(float(gain_db)))
    note.add_text("stage_um", ", ".join(f"{value:.3f}" for value in stage.position))
    Picture.fromarray(np.round(image).astype(np.uint16)).save(path, format="PNG", pnginfo=note)
    print(f"Reference of {image.shape[1]} x {image.shape[0]} pixels saved in {path}")
    if any(cut(saturated, centre).mean() > SATURATED for centre in find_spots(image)):
        print("Its spots are saturated: take it again with a shorter exposure_ms")
    return load_reference(path)


def load_reference(path: str | Path) -> Reference:
    """The reference in `path`: an image kept by `take_reference`, or else a picture of the
    ThorCam window, such as a screenshot."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"{path} is {'empty' if path.is_file() else 'missing'}: on an aligned waveguide device, "
            "keep its image with take_reference(stage, path), or save a screenshot of the ThorCam view there"
        )
    with Picture.open(path) as picture:
        text = getattr(picture, "text", {})
        gray = picture if picture.mode in ("I;16", "I", "F", "L") else picture.convert("L")
        image = np.asarray(gray, dtype=float)
    if "exposure_ms" in text:
        return Reference(image, float(text["exposure_ms"]), float(text.get("gain_db", 0.0)))
    return Reference(from_thorcam_view(image), thorcam_view=True)


def from_thorcam_view(view: np.ndarray) -> np.ndarray:
    """The camera image behind a picture of the ThorCam window, which shows it rotated
    counter-clockwise and then flipped left-right: its settings on this setup."""
    return np.rot90(np.fliplr(view), 3)


def show_reference(reference: Reference | str | Path) -> None:
    """Show the reference as the camera gives it, with a box around each spot that is compared."""
    reference = as_reference(reference)
    height, width = reference.image.shape
    figure, (axes,) = new_figure(width=8, height=8 * height / width + 0.6)
    axes.imshow(reference.image, cmap="gray", vmin=0, vmax=np.percentile(reference.image, 99.9))
    axes.grid(False)
    axes.set_xlabel("Pixel")
    axes.set_ylabel("Pixel")
    spots = find_spots(reference.image)
    for row, column in spots:
        corner = (column - BOX_PX / 2, row - BOX_PX / 2)
        axes.add_patch(Rectangle(corner, BOX_PX, BOX_PX, fill=False, edgecolor=LIGHT["red"], linewidth=1.5))
    kind = "from a ThorCam view" if reference.thorcam_view else f"{reference.exposure_ms:g} ms, {reference.gain_db:g} dB"
    set_title(axes, f"Reference: {width} x {height} pixels, {kind}, {len(spots)} spots")
    display(Image(png(figure), width=shown_width(figure)))


def as_reference(reference: Reference | str | Path) -> Reference:
    return reference if isinstance(reference, Reference) else load_reference(reference)


# --- Match -----------------------------------------------------------------------------------------


def blurred(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """The image smoothed with a Gaussian of `sigma_px`; 0 leaves it as it is."""
    if sigma_px <= 0:
        return image
    rows, columns = np.fft.fftfreq(image.shape[0])[:, None], np.fft.rfftfreq(image.shape[1])[None, :]
    kernel = np.exp(-2 * np.pi**2 * sigma_px**2 * (rows**2 + columns**2))
    return np.fft.irfft2(np.fft.rfft2(image) * kernel, s=image.shape)


def find_spots(image: np.ndarray) -> list[tuple[float, float]]:
    """Centre (row, column) of every spot of light, from the top of the image down."""
    smooth = blurred(np.clip(image - np.median(image), 0, None), SPOT_BLUR_PX)
    rows, columns = np.indices(image.shape)
    centres: list[tuple[float, float]] = []
    highest = smooth.max()
    while highest > 0 and len(centres) < MAX_SPOTS:
        row, column = np.unravel_index(np.argmax(smooth), smooth.shape)
        if smooth[row, column] < SPOT_LEVEL * highest:
            break
        distance = np.hypot(rows - row, columns - column)
        weight = np.where((distance < SPOT_APART_PX / 2) & (smooth > 0.3 * smooth[row, column]), smooth, 0)
        centres.append((float((rows * weight).sum() / weight.sum()), float((columns * weight).sum() / weight.sum())))
        smooth = np.where(distance < SPOT_APART_PX, 0, smooth)
    return sorted(centres)


def cut(image: np.ndarray, centre: tuple[float, float], side: int = BOX_PX) -> np.ndarray:
    """The square of `side` pixels around `centre`; beyond the image its edge is repeated."""
    top, left = (round(value) - side // 2 for value in centre)
    if top < 0 or left < 0 or top + side > image.shape[0] or left + side > image.shape[1]:
        image, top, left = np.pad(image, side, mode="edge"), top + side, left + side
    return image[top : top + side, left : left + side]


def fine(box: np.ndarray) -> np.ndarray:
    """The fine pattern of a spot: its grains, without pixel noise and without its outline."""
    return blurred(box, FINE_PX[0]) - blurred(box, FINE_PX[1])


def spot_radius(box: np.ndarray) -> float:
    """Rms radius [pixels] of a spot, smoothed so that its grains do not count: it says how far
    the chip is from the focus, and little else while the beam is on the coupler."""
    smooth = blurred(np.clip(box - np.median(box), 0, None), SIZE_BLUR_PX)
    weight = np.where(smooth > SIZE_LEVEL * smooth.max(), smooth, 0)
    total = weight.sum()
    if total <= 0:
        return 0.0
    rows, columns = np.indices(box.shape)
    row, column = (rows * weight).sum() / total, (columns * weight).sum() / total
    return float(np.sqrt((((rows - row) ** 2 + (columns - column) ** 2) * weight).sum() / total))


def pattern_match(pattern: np.ndarray, other: np.ndarray, reach: int = REACH_PX) -> float:
    """Correlation of two fine patterns of the same size, the highest over displacements of up to
    `reach` pixels: 1 for the same pattern wherever it sits, about 0.3 for unrelated ones."""
    a, b = pattern - pattern.mean(), other - other.mean()
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if norm == 0:
        return 0.0
    correlation = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    near = np.r_[0 : reach + 1, -reach:0]  # displacements count around the corner of the array
    return float(correlation[np.ix_(near, near)].max() / norm)


def reference_boxes(reference: Reference, spots: list[tuple[float, float]]) -> list[np.ndarray]:
    """The square around every spot of the reference, at the scale of the camera image, whose
    spots are at `spots`."""
    centres = find_spots(reference.image)
    if len(centres) != len(spots):
        raise ValueError(
            f"The reference shows {len(centres)} spots, the camera image {len(spots)}: they must show the same beams"
        )
    scale = 1.0  # reference pixels per camera pixel
    if reference.thorcam_view:
        if len(spots) < 2:
            raise ValueError("A ThorCam view with one spot does not tell its magnification: use take_reference")
        scale = float(np.hypot(*np.subtract(centres[-1], centres[0])) / np.hypot(*np.subtract(spots[-1], spots[0])))
    boxes = [cut(reference.image, centre, round(BOX_PX * scale)) for centre in centres]
    if scale != 1.0:
        boxes = [np.asarray(Picture.fromarray(box.astype(np.float32)).resize((BOX_PX, BOX_PX), Picture.BILINEAR), dtype=float) for box in boxes]
    return boxes


class ImageMatch:
    """Looks at the camera image and compares its spots with those of the reference."""

    def __init__(self, camera: Camera, reference: Reference, *, frames: int = 2) -> None:
        self.camera, self.frames = camera, frames
        self.saturated = False  # in any image so far
        self.boxes: list[np.ndarray] = []  # of the newest image, one for each spot
        self.spots = find_spots(self._image(frames))  # they stay there while the chip moves
        if not self.spots:
            raise ValueError("The camera image shows no spot of light: is the LED off and the laser on?")
        self.reference_boxes = reference_boxes(reference, self.spots)
        self._patterns = [fine(box) for box in self.reference_boxes]
        self._radii = [spot_radius(box) for box in self.reference_boxes]

    def look(self, frames: int | None = None) -> Look:
        image = self._image(frames or self.frames)
        self.boxes = [cut(image, centre) for centre in self.spots]
        self.saturated |= any(np.mean(box >= self.camera.max_value) > SATURATED for box in self.boxes)
        match = float(np.mean([pattern_match(fine(box), pattern) for box, pattern in zip(self.boxes, self._patterns)]))
        # a beam that is partly off its coupler gives a larger spot: the smallest ratio is the one to trust
        ratio = min(spot_radius(box) / radius for box, radius in zip(self.boxes, self._radii))
        return Look(match, min(ratio, 1 / ratio) if ratio > 0 else 0.0)

    def _image(self, frames: int) -> np.ndarray:
        return np.mean([self.camera.snapshot() for _ in range(frames)], axis=0)


# --- Search ----------------------------------------------------------------------------------------


def align_to_image(
    stage: Stage,
    reference: Reference | str | Path,
    settings: ImageSettings = ImageSettings(),
    *,
    camera: Camera | None = None,
    show: bool = True,
) -> ImageAlignment:
    """Move the chip until the camera image matches the reference best; the stage stays there.

    1. Focus: z is scanned for where the spots are as large as the reference's. That can be on
       either side of the beams' focus: each is tried in turn, until one gives a good match.
    2. Position: x and y are scanned in turn and left at the best match of their patterns,
       again if the other has moved since; then z likewise.
    3. If no focus gave a good match that way, x and y are scanned as a grid.
    4. The same as 2 with the finer steps, around the position found.

    A good match is one of `settings.good_match` or more. If the match ends below it, the stage
    goes back to where it started: the start was too far off (more than about 1.5 um in x or y),
    or the couplers differ. The stop button ends the search and leaves the stage at the best
    match seen so far.
    """
    reference = as_reference(reference)
    exposure_ms = settings.exposure_ms or reference.exposure_ms or 10.0
    gain_db = (reference.gain_db or 0.0) if settings.gain_db is None else settings.gain_db
    with opened(stage, camera, exposure_ms, gain_db) as camera:
        matched = ImageMatch(camera, reference, frames=settings.frames)
        start, initial = stage.position, matched.look().match
        plot = MatchPlot(settings, matched, simulated=stage.describe()["simulated"]) if show else None
        scans: list[LineScan] = []
        seen_best = [initial, start]  # highest match so far and its position
        stopped = False

        def look(position: Position, frames: int | None = None) -> Look:
            try:
                stage.move_to(position)
            except TimeoutError:  # 1 Jan 2027: once in about 9000 moves the stage was 0.1 um short in time
                stage.move_to(position)
            seen = matched.look(frames)
            if seen.match > seen_best[0]:
                seen_best[:] = seen.match, position
            if plot is not None:
                plot.show_images()
            return seen

        try:
            best = search(start, stage.travel, settings, look, scans, plot.draw if plot else None)
        except KeyboardInterrupt:
            best, stopped = seen_best[1], True
        final = reached = look(best).match
        found = stopped or reached >= settings.good_match
        if not found:
            final = look(start).match
        if plot is not None:
            plot.draw(scans, wait=True)
    limits = window(start, stage.travel, settings.window_um)
    edges = tuple(
        axis for axis in settings.axes
        if min(abs(coordinate(best, axis) - limit) for limit in limits[axis]) < settings.step_um(axis, settings.steps_um[0]) / 2
    )
    return ImageAlignment(initial, final, stage.position, scans, found, reached, edges, matched.saturated, stopped)


def search(
    start: Position,
    travel: Position,
    settings: ImageSettings,
    look: Callable[..., Look],
    scans: list[LineScan],
    on_scan: Callable[[list[LineScan]], None] | None = None,
) -> Position:
    """The position of the best match. `look(position, frames)` moves there and compares the
    image; the scans are added to `scans`, the one under way included."""
    limits = window(start, travel, settings.window_um)
    coarse = settings.steps_um[0]
    sideways = tuple(axis for axis in settings.axes if axis != "z")
    position = start

    def scan(axis: Axis, step: float, half: float, kind: str = "match", frames: int | None = None) -> tuple[LineScan, list[Look]]:
        """Look along `axis` through `position`, within `half` of it and within the window."""
        centre = coordinate(position, axis)
        low, high = max(limits[axis][0], centre - half), min(limits[axis][1], centre + half)
        coordinates = centre + step * np.arange(np.ceil((low - centre) / step - 1e-9), np.floor((high - centre) / step + 1e-9) + 1)
        values, looks = np.full(len(coordinates), np.nan), []
        scans.append(LineScan(axis, step, coordinates, values, centre, kind))
        for index, value in enumerate(coordinates):
            looks.append(look(placed(position, axis, float(value)), frames))
            values[index] = looks[-1].size if kind == "size" else looks[-1].match
            if on_scan is not None:
                on_scan(scans)
        scans[-1] = LineScan(axis, step, coordinates, values, top_of(coordinates, values), kind)
        if on_scan is not None:
            on_scan(scans)
        return scans[-1], looks

    def settle(axes: tuple[Axis, ...], step: float, previous: float | None = None) -> None:
        """Scan the axes in turn and go to the top of each; again those that another has moved under."""
        nonlocal position
        waiting = list(axes)
        for _ in range(settings.max_scans):
            if not waiting:
                break
            axis = waiting.pop(0)
            size = settings.step_um(axis, step)
            half = settings.window_um if previous is None else 2 * settings.step_um(axis, previous)
            centre, top = coordinate(position, axis), scan(axis, size, half)[0].top
            if abs(top - centre) > size / 2:
                waiting = [*axes[axes.index(axis) + 1 :], *axes[: axes.index(axis)]]
            position = placed(position, axis, top)

    def raster() -> None:
        """Go to the best match on a grid of x and y: the single scans can end on a side maximum,
        one line of the coupler away in x and beside the peak in y."""
        nonlocal position
        base, found = position, (0.0, position)
        centre = coordinate(base, "y")
        low, high = max(limits["y"][0], centre - RASTER_UM), min(limits["y"][1], centre + RASTER_UM)
        for value in centre + coarse * np.arange(np.ceil((low - centre) / coarse - 1e-9), np.floor((high - centre) / coarse + 1e-9) + 1):
            position = placed(base, "y", float(value))
            row = scan("x", coarse, settings.window_um, "raster", 1)[0]
            if np.max(row.matches) > found[0]:
                found = (float(np.max(row.matches)), placed(position, "x", float(row.coordinates[np.argmax(row.matches)])))
        position = found[1]

    # Focus: the size of the spots tells it even while x and y are off; their pattern does not
    heights = [None]  # None: z stays as it is
    if "z" in settings.axes:
        sized, looks = scan("z", settings.step_um("z", coarse), settings.window_um, "size")
        heights = tops_of(sized.coordinates, sized.matches, [seen.match for seen in looks])
    tried = []  # (match, position) for every focus
    for use_raster in (False, True) if len(sideways) == 2 else (False,):
        for number, height in enumerate(heights):
            position = start if not use_raster else tried[number][1]
            if height is not None and not use_raster:
                position = placed(position, "z", height)
            if use_raster:
                raster()
            else:
                settle(sideways, coarse)
            if height is not None:
                settle(("z",), coarse)
            tried.append((look(position).match, position))
            if tried[-1][0] >= settings.good_match:
                break
        else:
            continue
        break
    position = max(tried, key=lambda each: each[0])[1]
    for previous, step in zip(settings.steps_um, settings.steps_um[1:]):
        settle(settings.axes, step, previous)
    return position


def tops_of(coordinates: np.ndarray, sizes: np.ndarray, matches: list[float]) -> list[float]:
    """Where the spots are as large as the reference's: every top of `sizes` of SAME_SIZE or more,
    or else the highest; the one whose pattern matches better first. There are two when the
    focus of the beams lies within the scan: one on either side of it."""
    tops = [
        index for index in range(len(sizes))
        if sizes[index] >= SAME_SIZE
        and (index == 0 or sizes[index] >= sizes[index - 1])
        and (index == len(sizes) - 1 or sizes[index] > sizes[index + 1])
    ] or [int(np.argmax(sizes))]
    tops = sorted(tops, key=lambda index: -matches[index])
    heights = []
    for index in tops:
        near = slice(max(index - 1, 0), index + 2)
        height = top_of(coordinates[near], sizes[near])
        if all(abs(height - other) > 1.0 for other in heights):  # not the same top twice, split by noise
            heights.append(height)
    return heights


def top_of(coordinates: np.ndarray, matches: np.ndarray) -> float:
    """Where the match is highest: the top of the parabola through the best point and its neighbours."""
    best = int(np.argmax(matches))
    if best in (0, len(matches) - 1):
        return float(coordinates[best])
    below, at, above = matches[best - 1 : best + 2]
    bend = below - 2 * at + above
    shift = 0.5 * (below - above) / bend if bend < 0 else 0.0
    return float(coordinates[best] + shift * (coordinates[best + 1] - coordinates[best]))


def window(start: Position, travel: Position, size_um: float) -> dict[Axis, tuple[float, float]]:
    """Lowest and highest coordinate of every chip axis: within half of `size_um` of the start, and within the travel."""
    return {
        axis: (max(0.0, coordinate(start, axis) - size_um / 2), min(coordinate(travel, axis), coordinate(start, axis) + size_um / 2))
        for axis in CHIP_TO_STAGE
    }


def coordinate(position: Position, chip_axis: Axis) -> float:
    return getattr(position, CHIP_TO_STAGE[chip_axis])


def placed(position: Position, chip_axis: Axis, value: float) -> Position:
    return position._replace(**{CHIP_TO_STAGE[chip_axis]: value})


@contextmanager
def opened(stage: Stage, camera: Camera | None, exposure_ms: float, gain_db: float) -> Iterator[Camera]:
    """`camera` if given, else the camera of this setup, held only while the block runs: the
    simulated one for a simulated stage."""
    if camera is not None:
        yield camera
        return
    if stage.describe()["simulated"]:
        camera = SimulatedCamera(stage, exposure_ms=exposure_ms, gain_db=gain_db)
    else:
        try:
            camera = ThorCamera(exposure_ms=exposure_ms, gain_db=gain_db)
        except Exception as error:
            raise ConnectionError(
                f"The camera could not be opened ({error}). ThorCam must not hold it: close its camera window"
            ) from error
    try:
        yield camera
    finally:
        camera.close()


# --- Display ---------------------------------------------------------------------------------------


class MatchPlot(LiveFigure):
    """Every spot of the reference beside the camera's, above the match along each scan: one panel
    for each chip axis, the newest scan dark, the earlier ones light, a dashed line where the stage went."""

    def __init__(self, settings: ImageSettings, matched: ImageMatch, *, simulated: bool = False) -> None:
        self._matched = matched
        self._images = widgets.Image(format="png")
        display(self._images)
        super().__init__(len(settings.axes), width=12, height=4)
        self._scans: list[LineScan] = []
        self._panels = dict(zip(settings.axes, self.axes))
        for axis, axes in self._panels.items():
            axes.set_xlabel(f"Chip {axis} [µm]")
            axes.set_ylim(0, 1)
        self.axes[0].set_ylabel("Match with the reference")
        self.figure.suptitle("Match along each scan" + " (simulated)" * simulated, fontsize=15)
        self.show_images()

    def draw(self, scans: list[LineScan], *, wait: bool = False) -> None:
        self._scans = list(scans)
        self.redraw(wait=wait)

    def show_images(self) -> None:
        self._images.value = side_by_side(self._matched.reference_boxes, self._matched.boxes)

    def _put_data(self) -> None:
        for axis, axes in self._panels.items():
            for line in list(axes.lines):
                line.remove()
            mine = [scan for scan in self._scans if scan.axis == axis]
            for scan in mine[:-1]:
                style = ":" if scan.kind == "size" else "-"
                axes.plot(scan.coordinates, scan.matches, color=LIGHT[AXIS_COLORS[axis]], linewidth=1, linestyle=style)
            for scan in mine[-1:]:
                plot_points(axes, scan.coordinates, scan.matches, AXIS_COLORS[axis])
                if scan.kind != "raster" and not np.isnan(scan.matches).any():
                    axes.axvline(scan.top, color=DARK[AXIS_COLORS[axis]], linestyle="--", linewidth=1)

    def png(self) -> bytes:
        with self._lock:
            self._put_data()
            for axes in self.axes:
                axes.relim(visible_only=True)
                axes.autoscale_view(scaley=False)
            return png(self.figure)


def side_by_side(reference_boxes: Sequence[np.ndarray], boxes: Sequence[np.ndarray]) -> bytes:
    """For every spot, the reference and the camera image as one PNG, each at its own brightness."""
    shown, gap = 2 * SHOWN_PX, 12
    pairs = list(zip(reference_boxes, boxes)) if boxes else [(box, None) for box in reference_boxes]
    sheet = Picture.new("L", (len(pairs) * (2 * shown + 3 * gap), shown), 255)
    for number, pair in enumerate(pairs):
        for side, (label, box) in enumerate(zip((f"reference, spot {number + 1}", f"camera, spot {number + 1}"), pair)):
            if box is None:
                continue
            middle = cut(np.asarray(box, dtype=float), (box.shape[0] / 2, box.shape[1] / 2), SHOWN_PX)
            top = max(float(np.percentile(middle, 99.9)), 1e-9)
            picture = Picture.fromarray(np.uint8(np.clip(middle / top, 0, 1) * 255)).resize((shown, shown))
            ImageDraw.Draw(picture).text((6, 4), label, fill=255)
            sheet.paste(picture, (number * (2 * shown + 3 * gap) + side * (shown + gap), 0))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


# --- Simulation ------------------------------------------------------------------------------------


class SimulatedCamera:
    """What the camera sees with the LED off: two beams, which do not move, scattered by the chip.
    Each spot is the beam, with a grain of its own, times the scattering of the coupler under it:
    its lines and a grain that every device has alike. The coupler moves with the stage, so the
    pattern changes within a fraction of a micrometer and comes back, weaker, one line further.
    Out of focus it blurs. The beams focus FOCUS_UM above the aligned chip, so the spots have
    the size of an aligned device's at two heights: there and as far beyond the focus.
    At the optimum of the virtual setup the image is that of an aligned device."""

    max_value = 1023
    PX_PER_UM, SHAPE, PATCH_PX = 8.0, (640, 320), 100  # a beam lights up the patch of +/- PATCH_PX around it
    BEAMS = ((120, 160), (520, 160))  # row and column of each beam: 50 um apart along chip x
    BEAM_UM, COUPLER_UM, PERIOD_UM = 3.0, 8.0, 2.5  # radius of a beam, size of a coupler, period of its lines
    FOCUS_UM, DEPTH_UM = 2.5, 2.45  # the beams' focus above the aligned chip, and their depth of focus

    def __init__(self, stage: Stage, *, exposure_ms: float = 10.0, gain_db: float = 0.0) -> None:
        self._setup = stage._setup
        self.exposure_ms, self.gain_db = exposure_ms, gain_db
        design = np.random.default_rng(7)  # not the setup's: beams and couplers are the same for every device
        offset = np.arange(-self.PATCH_PX, self.PATCH_PX + 1) / self.PX_PER_UM
        self._x, self._y = offset[:, None], offset[None, :]  # um from a beam; chip x runs down the image
        self._waves = [[(*design.uniform(-8, 8, 2), design.uniform(0, 2 * np.pi)) for _ in range(8)] for _ in self.BEAMS]
        self._beams = [  # the grain of each beam
            self._grain(self._x, self._y, [(*design.uniform(-6, 6, 2), design.uniform(0, 2 * np.pi)) for _ in range(8)])
            for _ in self.BEAMS
        ]

    def snapshot(self) -> np.ndarray:
        setup = self._setup
        time.sleep(0.03 * setup.time_scale)
        # chip z, x, y are stage x, y, z
        dz, dx, dy = (now - best for now, best in zip(setup.position, setup.optimum))
        image = np.full(self.SHAPE, 2.0)
        # the radius of the beams against that at the optimum
        wide = float(np.hypot(1, (dz - self.FOCUS_UM) / self.DEPTH_UM) / np.hypot(1, self.FOCUS_UM / self.DEPTH_UM))
        light = np.exp(-2 * (self._x**2 + self._y**2) / (self.BEAM_UM * wide) ** 2) / wide**2
        for (row, column), beam, waves, power in zip(self.BEAMS, self._beams, self._waves, (150.0, 120.0)):
            x, y = self._x - dx, self._y - dy  # um from the middle of the coupler
            lines = 1 + 0.6 * np.cos(2 * np.pi * x / self.PERIOD_UM)
            on_coupler = 0.5 * (1 + np.tanh((self.COUPLER_UM / 2 - np.maximum(np.abs(x), np.abs(y))) / 0.5))
            patch = power * light * beam * lines * (0.3 + on_coupler) * self._grain(x, y, waves)
            image[row - self.PATCH_PX : row + self.PATCH_PX + 1, column - self.PATCH_PX : column + self.PATCH_PX + 1] += patch
        image = blurred(image, 1.5 * float(np.hypot(1, 2 * dz)))
        image = image * self.exposure_ms / 10 * 10 ** (self.gain_db / 20) + setup.rng.normal(0, 2, self.SHAPE)
        return np.clip(image, 0, self.max_value).astype(np.uint16)

    @staticmethod
    def _grain(x: np.ndarray, y: np.ndarray, waves: list[tuple[float, float, float]]) -> np.ndarray:
        """A speckle of mean 1: the square of a sum of waves, each (rad/um along x, along y, phase)."""
        return sum(np.cos(kx * x + ky * y + phase) for kx, ky, phase in waves) ** 2 / (len(waves) / 2)

    def describe(self) -> dict[str, Any]:
        return {"model": type(self).__name__, "id": None, "simulated": True}

    def close(self) -> None:
        pass
