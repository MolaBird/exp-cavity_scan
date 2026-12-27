"""Fringes from the stray beam of the objective, and their cure.

Study `ana-cavity_scan/studies/2026-12-24_fringes_modeling`: the middle of the objective's secondary
mirror sends a little of the input beam straight into the output beam. It never reaches the chip, so
its fringes move with the height of the chip (chip z, stage x), with a period of 1.49 um (measured on
26 Dec), while the signal hardly changes. Two cures:
- read at z - P/2, z and z + P/2 and average X and Y 1:2:1; an error of the step leaves little, to
  first order, but every point waits for the lock-in three times;
- shake chip z as a sine of amplitude a while reading (dither): the fringes are averaged by
  J0(2 pi a / P), zero at a = 0.383 P, at no cost in time. An error of 5% in a leaves 6%.
"""

import time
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
from plotting import ManualScanPlot, new_figure, plot_points, png, set_title, shown_width
from storage import timestamp

PERIOD_UM = 1.49  # of the fringes along chip z, measured on 26 Dec (1.57 simulated in the study)
HEIGHT_STEP_UM = 0.75  # half of it
J0_ZERO = 2.4048  # first zero of the Bessel function J0
DITHER_UM = J0_ZERO / (2 * np.pi) * PERIOD_UM  # 0.570: a sine of this amplitude averages the fringes away
DITHER_HZ = 19.0  # played as 53 samples of 1 ms, 18.9 Hz; anything from 5 to 60 Hz leaves < 0.1% in 1 s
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
    dither_um: float = 0.0,
    dither_hz: float = DITHER_HZ,
    name: str = "",
    tags: str = "",
    notes: str = "",
    store: dm.Store | None = None,
) -> HeightScan:
    """Test 1 of the study: R along chip z at a fixed laser current, from the start - span/2 to + span/2.

    Fringes of the stray beam oscillate with a period of about 1.49 um; the signal itself hardly changes.
    The 1:2:1 average over -/+ `step_um`, made from the same readings, shows what the cure leaves.
    With `dither_um`, chip z is shaken around every point while it is read: at DITHER_UM the fringes
    vanish, so the scan tests the dither. The stage returns to the start at the end; the stop button
    ends the scan early. Saved as an entry.
    """
    simulated = bool(lockin.describe()["simulated"])
    offsets = np.linspace(-span_um / 2, span_um / 2, points)
    start, started = stage.position, timestamp()
    for end in (offsets[0], offsets[-1]):
        check_travel(shift_z(start, end), stage.travel)  # before anything moves
    name = name or f"{sample} fringes along chip z" + (f", dither ±{dither_um:.2f} µm" if dither_um else "")
    title = name + (" (simulated)" if simulated else "")
    plot = ManualScanPlot(
        title=title, signal_label=plotting.SIGNAL, unit=lockin.settings.unit, x_label=Z_LABEL,
        labels=("R at each height", f"1:2:1 over ±{step_um:.2f} µm"),
    )  # fmt: skip
    plot.axes[0].xaxis.set_major_locator(MultipleLocator(0.5))
    done: list[tuple[float, float, Reading]] = []  # offset, stage position (center of the dither), reading
    status, dither = "complete", None
    try:
        for offset in offsets:
            target = shift_z(start, offset)
            stage.move_to(target)  # also stops the dither
            if dither_um:
                dither = stage.start_dither(Z_STAGE, dither_um, dither_hz, center_um=getattr(target, Z_STAGE))
            reading = lockin.read(average_time_s, settle=True)
            done.append((float(offset), dither.center_um if dither else getattr(stage.position, Z_STAGE), reading))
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
        name,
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
            "dither": dither._asdict() | {"axis": f"chip z (stage {Z_STAGE})"} if dither else None,
            "instruments": {"lockin": lockin.describe(), "stage": stage.describe()},
        },
        tags=["height-scan", "fringes", tags] + ["dither"] * bool(dither_um) + ["simulated"] * simulated,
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


@dataclass
class DitherTest:
    """What the stage's sensor saw while chip z was shaken at one frequency."""

    frequency_hz: float  # as played
    asked_um: float  # amplitude
    spread_um: float  # amplitude from the spread of the readings: sqrt(2 (variance - variance at rest))
    spread_error_um: float  # for readings at random phases of the sine
    fit_um: float  # of the best sine near the frequency played; low if the times of the readings are off
    fit_hz: float
    times_s: np.ndarray
    positions_um: np.ndarray


def fit_sine(times_s: np.ndarray, values: np.ndarray, frequency_hz: float) -> tuple[float, float, float, float]:
    """Amplitude, frequency, phase and offset of the best sine within 3% of `frequency_hz`: with a reading
    every 100 ms, sines above 5 Hz have aliases further away that fit as well."""
    best = (np.inf, 0.0, 0.0, 0.0, 0.0)
    for frequency in frequency_hz * np.linspace(0.97, 1.03, 241):
        phase = 2 * np.pi * frequency * times_s
        design = np.c_[np.ones_like(times_s), np.sin(phase), np.cos(phase)]
        c, *_ = np.linalg.lstsq(design, values, rcond=None)
        left = float(np.sum((values - design @ c) ** 2))
        if left < best[0]:
            best = (left, float(np.hypot(c[1], c[2])), float(frequency), float(np.arctan2(c[2], c[1])), float(c[0]))
    return best[1:]


def dither_speed_test(
    stage: Stage,
    *,
    amplitude_um: float = DITHER_UM,
    frequencies_hz: Sequence[float] = (2.0, 9.5, DITHER_HZ),
    duration_s: float = 10.0,
    sample_ms: int = 1,
    poll_ms: int = 10,
) -> list[DitherTest]:
    """Shake chip z at each frequency, slowest first, and record the stage's own position sensor: does
    it make the motion asked for, and as much at the dither frequency as slowly?

    The amplitude comes from the spread of the readings, which does not need their exact times: a sine
    read at random moments spreads by amplitude / sqrt(2). The controller reports a position every
    100 ms, so 10 s give about 100 readings and the spread to about 3.5%; a sine fit, which needs their
    times, comes closer. The slowest frequency also checks that the controller takes the waveform in um:
    if not, the test stops there. The stage returns to its center. The fringes themselves check the
    amplitude to 1%: `height_scan(..., dither_um=DITHER_UM)` must come out flat.
    """
    center = getattr(stage.position, Z_STAGE)
    _, rest = stage.record(Z_STAGE, 1.0, poll_ms=poll_ms)
    noise = float(np.var(rest))
    tests: list[DitherTest] = []
    try:
        for frequency in sorted(frequencies_hz):
            dither = stage.start_dither(Z_STAGE, amplitude_um, frequency, center_um=center, sample_ms=sample_ms)
            time.sleep(0.3)  # let the sine run in
            times, positions = (np.asarray(values) for values in stage.record(Z_STAGE, duration_s, poll_ms=poll_ms))
            stage.stop_dither()
            if len(positions) < 10:
                raise RuntimeError(f"Only {len(positions)} different readings in {duration_s} s: no motion seen")
            spread = float(np.sqrt(max(2 * (positions.var() - noise), 0.0)))
            error = spread * 0.35 / np.sqrt(len(positions))  # sqrt(var(sin^2)) / (2 mean(sin^2)) per reading
            fit_um, fit_hz, _, _ = fit_sine(times, positions, dither.frequency_hz)
            tests.append(DitherTest(dither.frequency_hz, amplitude_um, spread, error, fit_um, fit_hz, times, positions))
            if not tests[1:] and (abs(positions.mean() - center) > 0.2 or not 0.7 < spread / amplitude_um < 1.3):
                raise RuntimeError(
                    f"At {dither.frequency_hz:.1f} Hz the stage moved around {positions.mean():.3f} ± {spread:.3f} um "
                    f"instead of {center:.3f} ± {amplitude_um:.3f} um: the waveform is not taken in um"
                )
    finally:
        stage.stop_dither()
    _report_dither(tests, center)
    return tests


def _report_dither(tests: list[DitherTest], center_um: float) -> None:
    gaps = np.concatenate([np.diff(test.times_s) for test in tests])
    print(f"Chip z (stage {Z_STAGE}) shaken around {center_um:.3f} um; a new reading every {1000 * np.median(gaps):.0f} ms")
    for test in tests:
        print(
            f"  {test.frequency_hz:5.1f} Hz: ±{test.spread_um:.3f} ± {test.spread_error_um:.3f} um from the spread "
            f"({100 * test.spread_um / test.asked_um:.0f}% of ±{test.asked_um:.3f}), ±{test.fit_um:.3f} um from a sine "
            f"fit at {test.fit_hz:.2f} Hz, {len(test.times_s)} readings"
        )
    if len(tests) > 1:
        slow, fast = tests[0], tests[-1]
        spread = fast.spread_um / slow.spread_um
        error = spread * np.hypot(fast.spread_error_um / fast.spread_um, slow.spread_error_um / slow.spread_um)
        fit = fast.fit_um / slow.fit_um
        verdict = (
            "no loss seen: the stage keeps up. The z scan with dither_um=DITHER_UM checks the amplitude to 1%"
            if min(spread + 2 * error, fit) > 0.97 else
            "the stage falls behind: lower dither_hz, or raise dither_um by this ratio"
        )  # fmt: skip
        print(f"At {fast.frequency_hz:.1f} Hz the stage makes {100 * spread:.0f} ± {100 * error:.0f}% (spread) and "
              f"{100 * fit:.1f}% (sine fit) of the motion at {slow.frequency_hz:.1f} Hz: {verdict}")  # fmt: skip
    figure, axes = new_figure(len(tests), width=4.2 * len(tests), height=3.6)
    fine = np.linspace(0, 1, 200)
    for panel, test in zip(axes, tests):
        _, _, phase, offset = fit_sine(test.times_s, test.positions_um, test.fit_hz)
        cycles = (test.fit_hz * test.times_s + phase / (2 * np.pi)) % 1
        plot_points(panel, cycles, test.positions_um - offset, "blue", joined=False)
        panel.plot(fine, test.asked_um * np.sin(2 * np.pi * fine), color="black", linewidth=1)
        panel.set(xlabel="Phase of the sine [cycles]", ylabel="Chip z - center [µm]")
        set_title(panel, f"{test.frequency_hz:.1f} Hz: ±{test.spread_um:.3f} of ±{test.asked_um:.3f} µm")
    display(Image(png(figure), width=shown_width(figure)))
