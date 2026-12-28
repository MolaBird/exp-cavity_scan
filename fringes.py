"""Test phase: the fringes of the objective's stray beam in manual scans. Uses the core modules, changes none.

Study `ana-cavity_scan/studies/2026-12-24_fringes_modeling`: the middle of the objective's secondary
mirror sends a little of the input beam straight into the output beam. It interferes with the signal,
which travels 6.25 cm further. Moving the chip along z (stage x) shifts the fringes, by one period
every 1.49 um (measured on 26 Dec), and hardly changes the signal.

- `compare_fringes`: contrast of the fringes in any manual scans, and the stray beam it takes.
- `ThreeHeightScan`: a manual scan that reads every point at chip z - P/2, z and z + P/2 and averages
  X and Y 1:2:1, which cancels the fringes.
- Dithering chip z instead, and the scan along chip z, are in `dither.py`.
"""

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import datman as dm
import numpy as np
from IPython.display import Image, display

import plotting  # plotting.SIGNAL is looked up when used, so a reload in any order works
from alignment import CHIP_TO_STAGE
from instruments.lockin import LockIn, Reading
from instruments.stage import Position, Stage
from manual_scan import LockInPoint, ManualScan, ManualSettings, read_lockin, resume_or_start
from plotting import DARK, LIGHT, ManualScanPlot, new_figure, plot_points, png, set_title, shown_width
from storage import read_table

HEIGHT_STEP_UM = 0.75  # half the period of the fringes along chip z
WEIGHTS = np.array([1, 2, 1]) / 4  # for z - step, z, z + step
Z_STAGE = CHIP_TO_STAGE["z"]  # stage axis that moves the chip along its growth direction
PATHS_CM = np.arange(5.5, 7.01, 0.02)  # path differences tried; the stray beam's is 6.25


# --- Three heights ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class HeightsPoint(LockInPoint):
    """X, Y and R of the 1:2:1 average over three heights; R of each height as well."""

    r_minus: float  # at chip z - step
    r_center: float  # at chip z: what a plain scan would give
    r_plus: float
    stage_z_um: float  # stage position along chip z, at the middle height


class HeightsPlot(ManualScanPlot):
    """The 1:2:1 average, and in gray the middle height alone: the plain scan, taken at the same time.
    With other `labels` and `x_label`, any cured curve beside its plain one."""

    def __init__(
        self,
        *,
        labels: tuple[str, str] = ("1:2:1 over three heights", "middle height alone"),
        x_label: str | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.middle: list[tuple[float, float]] = []  # current, R at the middle height
        self._middle = plot_points(self.axes[0], [], [], color="black")
        self._line.set_label(labels[0])
        self._middle.set_label(labels[1])
        if x_label:
            self.axes[0].set_xlabel(x_label)
        font = {"family": self.axes[0].title.get_fontfamily()}
        self.axes[0].legend(handles=[self._line, self._middle], loc="best", prop=font)

    def _put_data(self) -> None:
        super()._put_data()
        middle = np.array(self.middle[:]).reshape(-1, 2)
        self._middle.set_data(*middle[np.argsort(middle[:, 0])].T)


class ThreeHeightScan(ManualScan):
    """A manual scan that reads every point at three heights: three lock-in waits per click."""

    def __init__(
        self,
        lockin: LockIn,
        stage: Stage | None,
        settings: ManualSettings,
        step_um: float = HEIGHT_STEP_UM,
        *,
        store: dm.Store | None = None,
        show: bool = True,
    ) -> None:
        if stage is None or not settings.use_lockin or step_um <= 0:
            raise ValueError("Three heights need the stage, use_lockin=True and a step above 0")
        super().__init__(lockin, stage, settings, store=store, show=False)
        self.step_um = step_um
        self.center: Position | None = None
        self._returned = True  # False if the way back to the center failed: the stage is then off it
        title = settings.entry_name + " (simulated)" * self.simulated
        self.plot = HeightsPlot(
            title=title, signal_label=settings.signal[1], unit=lockin.settings.unit, show=False
        )
        self.controls.children = (*self.controls.children[:-1], self.plot.image)
        if show:
            display(self.controls)

    def _read(self) -> HeightsPoint:
        # One center for all points. The position the stage reads is up to 19 nm off the target it holds,
        # so going back to a fresh reading would walk it away; only a move from outside (alignment) sets a new one
        here = self.stage.position
        if self.center is None or (self._returned and np.abs(np.subtract(here, self.center)).max() > 0.1):
            self.center = here
        self._returned = False
        readings, monitors, heights = [], [], []
        try:
            for offset in (-self.step_um, 0.0, self.step_um):
                self.stage.move_to(shift_z(self.center, offset))
                reading, monitor = (  # both wait for the lock-in to settle first; the stage settles sooner
                    self._simulated_read()
                    if self.simulated
                    else read_lockin(self.lockin, self.settings.average_time_s)
                )
                readings.append(reading)
                monitors.append(monitor)
                heights.append(getattr(self.stage.position, Z_STAGE))
        finally:
            self.stage.move_to(self.center)
            self._returned = True
        average = combine(readings)
        return HeightsPoint(
            **self._current(np.concatenate(monitors)),
            x=average.x,
            y=average.y,
            r=average.r,
            phase_deg=average.phase_deg,
            r_std=average.r_std,
            reference_hz=average.reference_hz,
            overload=int(average.overload),
            r_minus=readings[0].r,
            r_center=readings[1].r,
            r_plus=readings[2].r,
            stage_z_um=heights[1],
        )

    def _save(self, point: HeightsPoint) -> None:
        super()._save(point)
        self.plot.middle.append((point.current_ma, point.r_center))

    def _metadata(self) -> dict[str, Any]:
        meta = super()._metadata()
        meta["scan"] |= {
            "height_step_um": self.step_um,
            "heights": f"X and Y averaged 1:2:1 over chip z - step, z, z + step (stage {Z_STAGE}); "
            "R of each height in r_minus, r_center, r_plus",
        }
        return meta | {"height_center_um": self.center._asdict() if self.center else None}


def resume_or_start_heights(
    previous: ManualScan | None,
    lockin: LockIn,
    stage: Stage | None,
    settings: ManualSettings,
    step_um: float = HEIGHT_STEP_UM,
) -> ManualScan:
    """Like `resume_or_start`, at three heights: rerunning the cell never ends a run."""
    if isinstance(previous, ThreeHeightScan) and previous.points and not previous.finished:
        return resume_or_start(previous, lockin, stage, settings)
    return ThreeHeightScan(lockin, stage, settings, step_um)


def shift_z(position: Position, offset_um: float) -> Position:
    """`position` moved along chip z."""
    return position._replace(**{Z_STAGE: getattr(position, Z_STAGE) + offset_um})


def combine(readings: Sequence[Reading]) -> Reading:
    """The 1:2:1 average of X and Y at three heights."""
    return Reading(
        x=float(WEIGHTS @ [r.x for r in readings]),
        y=float(WEIGHTS @ [r.y for r in readings]),
        r_std=float(np.sqrt(WEIGHTS**2 @ [r.r_std**2 for r in readings])),
        reference_hz=float(np.mean([r.reference_hz for r in readings])),
        overload=any(r.overload for r in readings),
    )


# --- Contrast --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FringeFit:
    contrast: float  # amplitude of the fringes relative to the signal
    error: float
    path_cm: float  # path difference that fits best
    signal: float  # median R
    noise: float  # what the fit leaves, relative to the signal
    current_ma: np.ndarray
    fringes: np.ndarray  # R over its smooth part, minus 1

    @property
    def stray(self) -> float:
        """R the stray beam alone would give: contrast = 2 sqrt(stray / signal)."""
        return self.signal * (self.contrast / 2) ** 2


def fit_contrast(current_ma: np.ndarray, r: np.ndarray, window_ma: tuple[float, float]) -> FringeFit:
    """One sine against the laser's wavenumber, on a smooth (quadratic) signal, within `window_ma`."""
    inside = (current_ma >= window_ma[0]) & (current_ma <= window_ma[1]) & (r > 0)
    if inside.sum() < 12:
        raise ValueError(f"Only {inside.sum()} points in {window_ma[0]:g}-{window_ma[1]:g} mA, 12 needed")
    order = np.argsort(current_ma[inside])
    current, log_r = current_ma[inside][order], np.log(r[inside][order])
    x, detuning = current - current.mean(), current - 80
    wavenumber = -0.13573 * detuning - 0.000413 * detuning**2  # 1/cm, from the water lines of 23 Dec
    best: tuple[Any, ...] | None = None
    for path in PATHS_CM:
        phase = 2 * np.pi * path * wavenumber
        design = np.c_[np.ones_like(x), x, x**2, np.cos(phase), np.sin(phase)]
        c, *_ = np.linalg.lstsq(design, log_r, rcond=None)
        left = log_r - design @ c
        if best is None or left @ left < best[0]:
            best = (left @ left, path, design, c)
    squares, path, design, c = best
    variance = squares / (len(x) - 6)  # five coefficients and the path
    contrast = float(np.hypot(*c[3:]))
    direction = c[3:] / contrast
    covariance = variance * np.linalg.inv(design.T @ design)[3:, 3:]
    return FringeFit(
        contrast=contrast,
        error=float(np.sqrt(direction @ covariance @ direction)),
        path_cm=float(path),
        signal=float(np.median(r[inside])),
        noise=float(np.sqrt(variance)),
        current_ma=current,
        fringes=np.expm1(log_r - design[:, :3] @ c[:3]),
    )


def compare_fringes(
    entries: Iterable["dm.Entry | ManualScan | str | None"], window_ma: tuple[float, float] = (55, 60)
) -> dict[str, FringeFit]:
    """Print and plot the fringes of manual scans (scans, entries or ids) in the same current window.

    Compare `stray`, not only the contrast: the contrast also falls when the coupling gets better, as
    1 / sqrt(signal). A scan at three heights appears twice: its middle height alone, and the average.
    Scans not finished yet (None) are left out.
    """
    fits: dict[str, FringeFit] = {}
    print(f"{window_ma[0]:g}-{window_ma[1]:g} mA     contrast       path      R [µV]   stray [µV]   noise")
    for item in entries:
        entry = item.entry if isinstance(item, ManualScan) else dm.get(item) if isinstance(item, str) else item
        if entry is None:
            continue
        table = read_table(entry)
        columns = {"r_center": ", middle height", "r": ", 1:2:1"} if "r_center" in table.dtype.names else {"r": ""}
        for column, which in columns.items():
            label = f"{entry.name}{which} ({entry.id[4:15]})"
            try:
                fit = fits[label] = fit_contrast(table["current_ma"], table[column], window_ma)
            except ValueError as error:
                print(f"  {label}: {error}")
                continue
            print(
                f"  {100 * fit.contrast:6.1f} ± {100 * fit.error:.1f}%   {fit.path_cm:.2f} cm   {1e6 * fit.signal:7.1f}"
                f"   {1e6 * fit.stray:8.3f}   {100 * fit.noise:6.1f}%   {label}"
            )
    if fits:
        _plot_fringes(fits)
    return fits


def _plot_fringes(fits: dict[str, FringeFit]) -> None:
    """The fringes of every scan on the same scale, one below the other."""
    figure, (axes,) = new_figure(height=2.5 + 1.1 * len(fits))
    spacing = 280 * max(np.abs(fit.fringes).max() for fit in fits.values())  # % of R
    for index, (label, fit) in enumerate(fits.items()):
        color = list(DARK)[index % len(DARK)]
        axes.axhline(-index * spacing, color=LIGHT["black"], linewidth=1, zorder=1)
        plot_points(axes, fit.current_ma, 100 * fit.fringes - index * spacing, color)
        axes.annotate(
            f"{label}: {100 * fit.contrast:.1f}%", (0.01, (0.5 - index) * spacing),
            xycoords=("axes fraction", "data"), color=DARK[color], fontsize=10, va="center",
            fontfamily=axes.title.get_fontfamily(),
        )  # fmt: skip
    axes.set_ylim((0.55 - len(fits)) * spacing, 0.65 * spacing)
    axes.set(xlabel="Laser current [mA]", ylabel="Fringes [% of R], shifted")
    set_title(axes, plotting.SIGNAL + " over its smooth part")
    display(Image(png(figure), width=shown_width(figure)))
