"""Test phase: align a device that gives no signal, such as a high-Q cavity off resonance, by its
camera image. Uses the core modules, changes none.

On an aligned waveguide device, `take_reference` keeps the camera image. On the cavity device,
`align_to_image` walks the chip axes as `align` does, with one difference: the signal it maximizes
is how much the camera image resembles the reference (1 for the same image). The device then sits
under the beam as the waveguide did.

The walk is done twice. First both images are blurred, which gives a wide slope towards the best
position and hides the lines of the grating couplers: sharp, they match again one period off.
Then it is done with the sharp images, for the last fraction of a micrometer.

Only one program can hold the camera: ThorCam must not have it open during a call. Each call
opens the camera and releases it again.
"""

import io
import signal
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ipywidgets as widgets
import numpy as np
from IPython.display import Image, display
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
from PIL import Image as Picture
from PIL import ImageDraw
from PIL.PngImagePlugin import PngInfo

from alignment import AlignmentPoint, AlignmentResult, AlignmentSettings, align, chip_position
from instruments.camera import Camera, ThorCamera
from instruments.lockin import Reading
from instruments.stage import Position, Stage
from plotting import DARK, AlignmentPlot, new_figure, png, set_title, shown_width

Roi = tuple[int, int, int, int]  # left, top, width, height [pixels]
IMAGE_SETTINGS = AlignmentSettings(coupler_size_um=6.0, min_gain=0.002)  # an image is steadier than the signal
BLUR_PX = (12.0, 0.0)  # of the walks, one after the other: 0 is the sharp image
LOWEST_MATCH = 1e-3  # the walk fits the logarithm of its signal, which must stay positive
SATURATED = 0.01  # this part of the pixels at the camera's highest value spoils the comparison
SHOWN_PX = 490  # width of each image shown during the walk


@dataclass(frozen=True)
class Reference:
    image: np.ndarray  # (height, width)
    exposure_ms: float | None = None  # None: the file does not say, as one saved by ThorCam
    gain_db: float | None = None


@dataclass(frozen=True)
class ImageAlignment:
    initial_match: float  # of the sharp images, before the walks
    final_match: float  # and where the stage was left
    position: Position  # where the stage was left, in stage coordinates
    walks: list[AlignmentResult]  # one for each blur
    saturated: bool = False

    def __str__(self) -> str:
        chip, points = chip_position(self.position), sum(len(walk.history) for walk in self.walks)
        text = (
            f"Match with the reference: {self.initial_match:.3f} -> {self.final_match:.3f} "
            f"at chip x, y, z = {', '.join(f'{p:.2f}' for p in chip)} um ({points} points)"
        )
        if self.walks and self.walks[-1].edge_axes:
            text += f"\nBest match at the window edge in {', '.join(self.walks[-1].edge_axes)}: run again"
        if self.saturated:
            text += "\nThe camera image is saturated: take the reference again with a shorter exposure_ms"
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
        saturated = float(np.mean(image >= camera.max_value))
    note = PngInfo()
    note.add_text("exposure_ms", repr(float(exposure_ms)))
    note.add_text("gain_db", repr(float(gain_db)))
    note.add_text("stage_um", ", ".join(f"{value:.3f}" for value in stage.position))
    Picture.fromarray(np.round(image).astype(np.uint16)).save(path, format="PNG", pnginfo=note)
    print(f"Reference of {image.shape[1]} x {image.shape[0]} pixels saved in {path}")
    if saturated > SATURATED:
        print(f"{saturated:.0%} of its pixels are saturated: take it again with a shorter exposure_ms")
    return load_reference(path)


def load_reference(path: str | Path) -> Reference:
    """The reference in `path`: one kept by `take_reference`, or an image saved by ThorCam."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"{path} is {'empty' if path.is_file() else 'missing'}: on an aligned waveguide device, "
            "keep its image with take_reference(stage, path)"
        )
    with Picture.open(path) as picture:
        text = getattr(picture, "text", {})
        gray = picture if picture.mode in ("I;16", "I", "F", "L") else picture.convert("L")
        image = np.asarray(gray, dtype=float)
    return Reference(image, *(float(text[key]) if key in text else None for key in ("exposure_ms", "gain_db")))


def show_reference(reference: Reference | str | Path, roi: Roi | None = None) -> None:
    """Show the reference with its pixel coordinates, and `roi` as a box: the part that is compared."""
    reference = as_reference(reference)
    height, width = reference.image.shape
    figure, (axes,) = new_figure(width=8, height=8 * height / width + 0.6)
    axes.imshow(reference.image, cmap="gray", vmin=0, vmax=np.percentile(reference.image, 99.9))
    axes.grid(False)
    axes.set_xlabel("Pixel")
    axes.set_ylabel("Pixel")
    if roi is not None:
        left, top, box_width, box_height = checked(roi, reference.image.shape)
        axes.add_patch(Rectangle((left, top), box_width, box_height, fill=False, edgecolor=DARK["red"], linewidth=1.5))
    exposure = "" if reference.exposure_ms is None else f", {reference.exposure_ms:g} ms, {reference.gain_db:g} dB"
    set_title(axes, f"Reference: {width} x {height} pixels{exposure}")
    display(Image(png(figure), width=shown_width(figure)))


def as_reference(reference: Reference | str | Path) -> Reference:
    return reference if isinstance(reference, Reference) else load_reference(reference)


# --- Match -----------------------------------------------------------------------------------------


def match(image: np.ndarray, reference: np.ndarray, roi: Roi | None = None) -> float:
    """How much `image` resembles `reference`, within `roi`: their correlation, 1 for the same
    image, whatever its brightness and contrast, and about 0 for unrelated ones."""
    a, b = (cropped(each, roi) - cropped(each, roi).mean() for each in (image, reference))
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / norm) if norm > 0 else 0.0


def blurred(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """The image smoothed with a Gaussian of `sigma_px`; 0 leaves it as it is."""
    if sigma_px <= 0:
        return image
    rows, columns = np.fft.fftfreq(image.shape[0])[:, None], np.fft.rfftfreq(image.shape[1])[None, :]
    kernel = np.exp(-2 * np.pi**2 * sigma_px**2 * (rows**2 + columns**2))
    return np.fft.irfft2(np.fft.rfft2(image) * kernel, s=image.shape)


def cropped(image: np.ndarray, roi: Roi | None) -> np.ndarray:
    if roi is None:
        return image
    left, top, width, height = roi
    return image[top : top + height, left : left + width]


def checked(roi: Roi, shape: tuple[int, ...]) -> Roi:
    left, top, width, height = roi
    if min(left, top) < 0 or min(width, height) < 2 or left + width > shape[1] or top + height > shape[0]:
        raise ValueError(f"roi = {roi} (left, top, width, height) does not fit the image of {shape[1]} x {shape[0]} pixels")
    return roi


class ImageMatch:
    """Stands in for the lock-in in `align`: its reading is the match of the camera image with
    the reference, both blurred by `blur_px`."""

    def __init__(self, camera: Camera, reference: np.ndarray, *, roi: Roi | None = None, frames: int = 2) -> None:
        self.camera, self.reference, self.roi, self.frames = camera, reference, roi, frames
        self.settings = SimpleNamespace(unit="")  # the plot of the walk asks for the unit of the signal
        self.frame: np.ndarray | None = None  # the newest image
        self.saturated = False  # in any image so far
        self.blur_px = 0.0

    @property
    def blur_px(self) -> float:
        return self._blur_px

    @blur_px.setter
    def blur_px(self, sigma_px: float) -> None:
        self._blur_px, self._blurred_reference = sigma_px, blurred(self.reference, sigma_px)

    def read(self, average_time_s: float = 0.0, *, settle: bool = False) -> Reading:
        """The match of a new image; `frames` images are averaged, the two arguments are the lock-in's."""
        frame = np.mean([self.camera.snapshot() for _ in range(self.frames)], axis=0)
        if frame.shape != self.reference.shape:
            raise ValueError(
                f"The camera image is {frame.shape[1]} x {frame.shape[0]} pixels, the reference "
                f"{self.reference.shape[1]} x {self.reference.shape[0]}: take the reference with take_reference"
            )
        self.frame = frame
        saturated = bool(np.mean(cropped(frame, self.roi) >= self.camera.max_value) > SATURATED)
        self.saturated |= saturated
        value = match(blurred(frame, self.blur_px), self._blurred_reference, self.roi)
        return Reading(x=max(value, LOWEST_MATCH), y=0.0, r_std=0.0, reference_hz=0.0, overload=saturated)

    def describe(self) -> dict[str, Any]:
        return self.camera.describe()


# --- Walk ------------------------------------------------------------------------------------------


def align_to_image(
    stage: Stage,
    reference: Reference | str | Path,
    settings: AlignmentSettings = IMAGE_SETTINGS,
    *,
    roi: Roi | None = None,
    blur_px: Sequence[float] = BLUR_PX,
    frames: int = 2,
    exposure_ms: float | None = None,
    gain_db: float | None = None,
    camera: Camera | None = None,
    show: bool = True,
) -> ImageAlignment:
    """Walk the chip axes until the camera image resembles the reference most; the stage stays there.

    One walk for each blur in `blur_px`, in that order. `roi` compares only a part of the image,
    such as the input coupler. Exposure and gain are those of the reference unless given.
    Interrupting the kernel ends it at the best position seen.
    """
    reference = as_reference(reference)
    if roi is not None:
        checked(roi, reference.image.shape)
    exposure_ms = exposure_ms or reference.exposure_ms or 10.0
    gain_db = reference.gain_db or 0.0 if gain_db is None else gain_db
    with opened(stage, camera, exposure_ms, gain_db) as camera, noting_interrupt() as interrupted:
        matched = ImageMatch(camera, reference.image, roi=roi, frames=frames)
        initial = matched.read().r
        plot = MatchPlot(settings, matched) if show else None
        walks = []
        for sigma_px in blur_px:
            matched.blur_px = sigma_px
            if plot is not None:
                plot.new_walk(f"blur {sigma_px:g} px" if sigma_px else "sharp")
            walks.append(align(stage, matched, settings, on_point=plot.add if plot else lambda point: None))
            if interrupted.is_set():
                break
        matched.blur_px = 0.0
        final = matched.read().r
        if plot is not None:
            plot.show_frame()
    return ImageAlignment(initial, final, stage.position, walks, matched.saturated)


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


@contextmanager
def noting_interrupt() -> Iterator[threading.Event]:
    """An event that is set when the kernel is interrupted in the block. The interrupt is raised as
    usual: `align` catches it and ends its walk, which alone would not tell the caller."""
    noted = threading.Event()
    try:
        previous = signal.getsignal(signal.SIGINT)

        def note(*arguments: Any) -> None:
            noted.set()
            if callable(previous):
                previous(*arguments)

        signal.signal(signal.SIGINT, note)
    except ValueError:  # not in the main thread
        yield noted
        return
    try:
        yield noted
    finally:
        signal.signal(signal.SIGINT, previous)


class MatchPlot(AlignmentPlot):
    """The walk as `AlignmentPlot` draws it, below the reference and the camera image."""

    def __init__(self, settings: AlignmentSettings, matched: ImageMatch) -> None:
        self._matched = matched
        self._frames = widgets.Image(format="png", layout=widgets.Layout(width=f"{2 * SHOWN_PX + 20}px"))
        display(self._frames)
        super().__init__(settings, matched)
        axes = self.axes[0]
        axes.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        axes.set_ylabel("Match with the reference")
        set_title(axes, "Match during the walk" + " (simulated)" * bool(matched.describe()["simulated"]))
        self.show_frame()

    def add(self, point: AlignmentPoint) -> None:
        self.show_frame()
        super().add(point)

    def show_frame(self) -> None:
        self._frames.value = side_by_side(self._matched.reference, self._matched.frame, self._matched.roi)

    def new_walk(self, label: str) -> None:
        """Mark where the next walk starts."""
        axes, start = self.axes[0], len(self.points) - 0.5
        with self._lock:
            axes.axvline(start, color=DARK["black"], linestyle="--", linewidth=0.8)
            axes.annotate(label, (start, 1), xycoords=("data", "axes fraction"), xytext=(4, -12), textcoords="offset points")


def side_by_side(reference: np.ndarray, frame: np.ndarray | None, roi: Roi | None) -> bytes:
    """The reference and the camera image as one PNG, each with `roi` as a box."""
    scale = SHOWN_PX / reference.shape[1]
    size = (SHOWN_PX, round(reference.shape[0] * scale))
    sheet = Picture.new("L", (2 * SHOWN_PX + 20, size[1]), 255)
    for number, (label, image) in enumerate((("reference", reference), ("camera", frame))):
        if image is None:
            continue
        top = max(float(np.percentile(image[::4, ::4], 99.9)), 1e-9)  # of every 16th pixel: fast enough
        picture = Picture.fromarray(np.uint8(np.clip(image / top, 0, 1) * 255)).resize(size)
        draw = ImageDraw.Draw(picture)
        if roi is not None:
            left, upper, width, height = (value * scale for value in roi)
            draw.rectangle((left, upper, left + width, upper + height), outline=255)
        draw.text((6, 4), label, fill=255)
        sheet.paste(picture, (number * (SHOWN_PX + 20), 0))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


# --- Simulation ------------------------------------------------------------------------------------


class SimulatedCamera:
    """The chip as a camera above it sees it: two grating couplers joined by the nanobeam, which
    move with the stage and blur out of focus, and the laser's light where it meets the input
    coupler. At the optimum of the virtual setup the beam is on the input coupler, in focus."""

    max_value = 1023
    PX_PER_UM, SHAPE = 4.0, (360, 480)
    BEAM = (120.0, 180.0)  # column and row of the laser beam, which does not move
    COUPLER_UM, DISTANCE_UM, PERIOD_UM = 8.0, 50.0, 2.0  # size and distance of the couplers, period of their lines

    def __init__(self, stage: Stage, *, exposure_ms: float = 10.0, gain_db: float = 0.0, transmits: bool = True) -> None:
        self._setup = stage._setup
        self.exposure_ms, self.gain_db = exposure_ms, gain_db
        self.transmits = transmits  # light also leaves the output coupler: a waveguide, or a cavity on resonance

    def snapshot(self) -> np.ndarray:
        setup = self._setup
        time.sleep(0.03 * setup.time_scale)
        # chip z, x, y are stage x, y, z
        dz, dx, dy = (now - best for now, best in zip(setup.position, setup.optimum))
        row, column = np.mgrid[0 : self.SHAPE[0], 0 : self.SHAPE[1]]
        x = (column - self.BEAM[0]) / self.PX_PER_UM - dx  # um from the input coupler
        y = (row - self.BEAM[1]) / self.PX_PER_UM - dy
        edge = float(np.hypot(0.4, 0.5 * dz))  # softness of every edge [um], more out of focus
        lines = np.exp(-2 * (np.pi * edge / self.PERIOD_UM) ** 2) * np.cos(2 * np.pi * x / self.PERIOD_UM)
        image = np.full(self.SHAPE, 60.0)
        for offset in (0.0, self.DISTANCE_UM):
            image += 150 * _box(x - offset, self.COUPLER_UM / 2, edge) * _box(y, self.COUPLER_UM / 2, edge) * (1 + 0.5 * lines)
        image += 60 * _box(x - self.DISTANCE_UM / 2, self.DISTANCE_UM / 2, edge) * _box(y, 0.5, edge)
        coupled = float(np.exp(-2 * (dx**2 + dy**2) / 3.0**2 - 2 * dz**2 / 10.0**2))
        spot = 2.0 + 0.3 * abs(dz)  # radius of the scattered light [um]
        image += 300 * coupled * np.exp(-2 * ((x + dx) ** 2 + (y + dy) ** 2) / spot**2)
        if self.transmits:
            image += 150 * coupled * np.exp(-2 * ((x - self.DISTANCE_UM) ** 2 + y**2) / spot**2)
        image = image * self.exposure_ms / 10 * 10 ** (self.gain_db / 20) + setup.rng.normal(0, 3, self.SHAPE)
        return np.clip(image, 0, self.max_value).astype(np.uint16)

    def describe(self) -> dict[str, Any]:
        return {"model": type(self).__name__, "id": None, "simulated": True}

    def close(self) -> None:
        pass


def _box(distance: np.ndarray, half_width: float, edge: float) -> np.ndarray:
    """1 within `half_width` of 0, falling to 0 over `edge`."""
    return 0.5 * (1 + np.tanh((half_width - np.abs(distance)) / edge))
