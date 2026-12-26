"""Fringes from the stray beam of the objective, and their cure.

Study `ana-cavity_scan/studies/2026-12-24_fringes_modeling`: the middle of the objective's secondary
mirror sends a little of the input beam straight into the output beam. It never reaches the chip, so
its fringes move with the height of the chip (chip z, stage x), with a period of about 1.57 um, while
the signal hardly changes. Reading at z - P/2, z and z + P/2 and averaging X and Y with weights
1:2:1 cancels them; an error of the step leaves little, to first order.
"""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TypeVar

import datman as dm
import numpy as np
from IPython.display import Image, display
from matplotlib.ticker import MultipleLocator

import plotting  # plotting.SIGNAL is looked up when used, so a reload in any order works
from alignment import CHIP_TO_STAGE
from instruments.lockin import LockIn, Reading
from instruments.stage import Position, Stage, check_travel
from plotting import ManualScanPlot, shown_width
from storage import timestamp

PERIOD_UM = 1.57  # of the fringes along chip z, simulated in the study
HEIGHT_STEP_UM = 0.78  # about half of it
WEIGHTS = (1, 2, 1)  # for z - step, z, z + step
Z_STAGE = CHIP_TO_STAGE["z"]  # stage axis that moves the chip along its growth direction
Z_LABEL = "Chip z from the start [µm]"
T = TypeVar("T")


def at_heights(
    stage: Stage, step_um: float, read: Callable[[], T], center: Position | None = None
) -> list[tuple[float, T]]:
    """`read()` at chip z - step, z and z + step around `center`, as (stage position along chip z, result);
    the stage returns to `center` afterwards, also after an error.

    Give the same `center` for every point of a scan: the position the stage reads is a few nm off the
    target it holds (18.6, -6.7, 7.9 nm along stage x, y, z on 26 Dec), so starting from a fresh reading
    each time would walk the stage away by that much per point.
    """
    start = stage.position if center is None else center
    results = []
    try:
        for offset in (-step_um, 0.0, step_um):
            stage.move_to(shift_z(start, offset))
            result = read()  # waits for the lock-in to settle, by which time the stage has too
            results.append((getattr(stage.position, Z_STAGE), result))
    finally:
        stage.move_to(start)
    return results


def combine(readings: Sequence[Reading]) -> Reading:
    """The 1:2:1 average of the readings at three heights, of X and Y."""
    weights = np.array(WEIGHTS) / sum(WEIGHTS)
    return Reading(
        x=float(weights @ [r.x for r in readings]),
        y=float(weights @ [r.y for r in readings]),
        r_std=float(np.sqrt(weights**2 @ [r.r_std**2 for r in readings])),
        reference_hz=float(np.mean([r.reference_hz for r in readings])),
        overload=any(r.overload for r in readings),
    )


def shift_z(position: Position, offset_um: float) -> Position:
    """`position` moved along chip z."""
    return position._replace(**{Z_STAGE: getattr(position, Z_STAGE) + offset_um})


def fit_fringes(z_um: np.ndarray, r: np.ndarray, periods_um: Sequence[float] | None = None) -> dict[str, float]:
    """A sine on a quadratic baseline, R = c0 + c1 z + c2 z^2 + a cos(2 pi z / P) + b sin(...),
    for the period P of `periods_um` that fits best. Amplitude relative to the mean of R."""
    periods = np.arange(1.0, 2.405, 0.005) if periods_um is None else np.asarray(periods_um)
    z = z_um - z_um.mean()
    best: dict[str, float] = {}
    for period in periods:
        phase = 2 * np.pi * z / period
        basis = np.c_[np.ones_like(z), z, z**2, np.cos(phase), np.sin(phase)]
        coefficients, *_ = np.linalg.lstsq(basis, r, rcond=None)
        residual = float(np.std(r - basis @ coefficients))
        if not best or residual < best["residual"]:
            best = {"period_um": float(period), "amplitude": float(np.hypot(*coefficients[3:]) / np.mean(r)),
                    "residual": residual}  # fmt: skip
    best["residual"] /= float(np.mean(r))
    return best


@dataclass
class HeightScan:
    """R against chip z at a fixed laser current, and the 1:2:1 average made from it."""

    offsets_um: np.ndarray  # chip z from the start
    readings: list[Reading]
    step_um: float  # of the 1:2:1 average shown
    unit: str  # of X, Y and R
    fit: dict[str, float]  # of R: period and amplitude of the fringes
    fit_combined: dict[str, float]  # of the 1:2:1 average, at the same period
    entry: dm.Entry | None = None

    def combined(self, step_um: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Offsets, and R of the 1:2:1 average over offset -/+ step, from X and Y interpolated."""
        step = self.step_um if step_um is None else step_um
        z = self.offsets_um
        inside = (z - step >= z.min() - 1e-9) & (z + step <= z.max() + 1e-9)
        parts = []
        for values in (np.array([r.x for r in self.readings]), np.array([r.y for r in self.readings])):
            shifted = (w * np.interp(z[inside] + d, z, values) for w, d in zip(WEIGHTS, (-step, 0, step)))
            parts.append(sum(shifted) / sum(WEIGHTS))
        return z[inside], np.hypot(*parts)

    def __str__(self) -> str:
        fit, cured = self.fit, self.fit_combined
        return (
            f"Fringes along chip z: period {fit['period_um']:.2f} um, amplitude {100 * fit['amplitude']:.2f}% "
            f"of R (fit residual {100 * fit['residual']:.2f}%). 1:2:1 over -/+ {self.step_um:.2f} um: "
            f"{100 * cured['amplitude']:.2f}% left. Step for this period: {fit['period_um'] / 2:.2f} um"
        )


def height_scan(
    lockin: LockIn,
    stage: Stage,
    *,
    sample: str,
    span_um: float = 4.0,
    points: int = 31,
    average_time_s: float = 1.0,
    step_um: float = HEIGHT_STEP_UM,
    name: str = "",
    tags: str = "",
    notes: str = "",
    store: dm.Store | None = None,
) -> HeightScan:
    """Test 1 of the study: R along chip z at a fixed laser current, from the start - span/2 to + span/2.

    Fringes of the stray beam oscillate with a period of about 1.57 um; the signal itself hardly changes.
    The 1:2:1 average over -/+ `step_um`, made from the same readings, shows what the cure leaves.
    The stage returns to the start at the end; the stop button ends the scan early. Saved as an entry.
    """
    simulated = bool(lockin.describe()["simulated"])
    offsets = np.linspace(-span_um / 2, span_um / 2, points)
    start, started = stage.position, timestamp()
    for end in (offsets[0], offsets[-1]):
        check_travel(shift_z(start, end), stage.travel)  # before anything moves
    title = (name or f"{sample} fringes along chip z") + (" (simulated)" if simulated else "")
    plot = ManualScanPlot(
        title=title, signal_label=plotting.SIGNAL, unit=lockin.settings.unit, x_label=Z_LABEL,
        labels=("R at each height", f"1:2:1 over ±{step_um:.2f} µm"),
    )  # fmt: skip
    plot.axes[0].xaxis.set_major_locator(MultipleLocator(0.5))
    done: list[tuple[float, float, Reading]] = []  # offset, stage position, reading
    status = "complete"
    try:
        for offset in offsets:
            stage.move_to(shift_z(start, offset))
            reading = lockin.read(average_time_s, settle=True)
            done.append((float(offset), getattr(stage.position, Z_STAGE), reading))
            plot.add(offset, reading.r)
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        stage.move_to(start)
    if len(done) < 8:
        raise RuntimeError(f"Only {len(done)} points: too few for a fit, nothing saved")
    readings = [reading for *_, reading in done]
    z = np.array([offset for offset, *_ in done])
    scan = HeightScan(z, readings, step_um, lockin.settings.unit, fit_fringes(z, np.array([r.r for r in readings])), {})
    cured_z, cured_r = scan.combined()
    scan.fit_combined = fit_fringes(cured_z, cured_r, [scan.fit["period_um"]]) if len(cured_z) >= 6 else {"amplitude": np.nan}
    plot.second = list(zip(cured_z, cured_r))
    plot.redraw(wait=True)
    print(scan)
    scan.entry = (store or dm.store()).save(
        name or f"{sample} fringes along chip z",
        {"height_scan.csv": {
            "offset_um": z, "stage_um": [position for _, position, _ in done],
            "x": [r.x for r in readings], "y": [r.y for r in readings], "r": [r.r for r in readings],
            "r_std": [r.r_std for r in readings], "reference_hz": [r.reference_hz for r in readings],
            "overload": [int(r.overload) for r in readings],
        }},
        meta={
            "sample": sample, "status": status, "simulated": simulated, "started": started, "finished": timestamp(),
            "scan": {"axis": f"chip z (stage {Z_STAGE})", "start_um": start._asdict(), "span_um": span_um,
                     "points": points, "average_time_s": average_time_s, "laser": "current held by hand"},
            "lockin": asdict(lockin.settings), "signal_unit": f"{lockin.settings.unit} rms",
            "fringes": scan.fit, "combined": {"step_um": step_um, "weights": WEIGHTS, **scan.fit_combined},
            "instruments": {"lockin": lockin.describe(), "stage": stage.describe()},
        },
        tags=["height-scan", "fringes", tags] + ["simulated"] * simulated,
        notes=notes,
        priority=-1 if simulated else 0,
        preview=plot.png(),
    )  # fmt: skip
    print(f"Saved as {scan.entry.id}: {scan.entry.name}")
    return scan


def show_step(scan: HeightScan, step_um: float) -> None:
    """The scan with the 1:2:1 average over -/+ `step_um` instead, to try another step afterwards."""
    plot = ManualScanPlot(
        title=f"1:2:1 over ±{step_um:.2f} µm", signal_label=plotting.SIGNAL, unit=scan.unit,
        x_label=Z_LABEL, labels=("R at each height", "1:2:1 average"), show=False,
    )  # fmt: skip
    plot.axes[0].xaxis.set_major_locator(MultipleLocator(0.5))
    plot.points = [(z, r.r) for z, r in zip(scan.offsets_um, scan.readings)]
    plot.second = list(zip(*scan.combined(step_um)))
    display(Image(plot.png(), width=shown_width(plot.figure)))
