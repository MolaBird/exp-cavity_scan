"""Test phase: shake chip z during each reading, so that the fringes of the objective's stray beam
average away. Uses the core modules, changes none.

The fringes move by one period when the chip moves 1.49 um along z (stage x). A sine of amplitude
0.570 um averages them to zero (first zero of the Bessel function J0), if a reading spans whole
periods of the sine.

The BPC303 plays the sine itself, in closed loop. A position it is told reaches the stage through a
lag of 60 ms (measured on 27 Dec: the same for moves of 0.2 to 10 um and from 1.9 to 18 Hz), so the
sine asked for is larger than the motion wanted: +-3.9 um at 18 Hz. Measured that way: +-0.569 um
at 18 Hz, +-0.574 um at 2 Hz. The sine is centred within 0.03 um of where the stage was held, and
the stage is back there, within 1 nm, 0.4 s after the waveform stops. A signal on EXT IN goes
through a lag as well (10% of it arrives at 18 Hz) and adds to the sine: leave it unconnected.

- `dithering`: `with dithering(stage): ...` shakes chip z inside the block.
- `check_dither`: the motion as the stage's own sensor sees it.
- `DitherScan`: a manual scan that shakes chip z during each reading and holds still in between.
- `z_scan`: R along chip z at a fixed laser current, plain and shaken: the fringes must vanish.
"""

import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any, TypeVar

import datman as dm
import numpy as np
from matplotlib.ticker import MultipleLocator

import plotting  # plotting.SIGNAL is looked up when used, so a reload in any order works
from fringes import Z_STAGE, HeightsPlot, shift_z
from instruments.lockin import LockIn, Reading
from instruments.stage import Position, Stage, _to_float
from manual_scan import LockInPoint, ManualScan, ManualSettings, read_lockin, resume_or_start
from storage import timestamp

PERIOD_UM = 1.49  # of the fringes along chip z, measured on 26 Dec
J0_ZERO = 2.4048
DITHER_UM = J0_ZERO / (2 * math.pi) * PERIOD_UM  # 0.570: a sine of this amplitude averages the fringes away
DITHER_HZ = 18.0
LAG_S = 0.060  # of the BPC303 between the position it is told and the motion
VALUE_S = 1.05e-3  # how long one value of its waveform plays when 1 ms is asked
MAX_VALUES = 7999  # in its waveform table
PHASES = 8  # points of the sine at which the simulated stage is read
T = TypeVar("T")


@dataclass(frozen=True)
class Dither:
    center_um: float  # of the stage axis that moves chip z
    amplitude_um: float  # motion wanted
    demand_um: float  # amplitude asked of the controller: larger, because of its lag
    frequency_hz: float  # as played
    values: int  # in one period of the waveform

    @property
    def period_s(self) -> float:
        return 1 / self.frequency_hz


def plan_dither(
    center_um: float, amplitude_um: float = DITHER_UM, frequency_hz: float = DITHER_HZ, travel_um: float = 20.0
) -> Dither:
    """The sine to ask for; fails if it does not fit the travel or the lag is not known at this frequency."""
    if amplitude_um <= 0 or not 1 <= frequency_hz <= 20:
        raise ValueError("The amplitude must be positive, the frequency 1 to 20 Hz (the lag is measured up to 18 Hz)")
    values = round(1 / (frequency_hz * VALUE_S))
    played_hz = 1 / (values * VALUE_S)
    demand_um = amplitude_um * math.hypot(1, 2 * math.pi * played_hz * LAG_S)
    if values > MAX_VALUES or center_um - demand_um < 0 or center_um + demand_um > travel_um:
        raise ValueError(
            f"A sine of ±{demand_um:.2f} um (for ±{amplitude_um:.2f} um of motion at {played_hz:.1f} Hz) around "
            f"{center_um:.2f} um does not fit the travel of 0-{travel_um:.0f} um: move chip z or lower the frequency"
        )
    return Dither(center_um, amplitude_um, demand_um, played_hz, values)


def waveform(dither: Dither) -> np.ndarray:
    """One period of the positions to ask for [um], starting at the center."""
    return dither.center_um + dither.demand_um * np.sin(2 * np.pi * np.arange(dither.values) / dither.values)


def whole_periods(average_s: float, dither: Dither) -> float:
    """`average_s` as the nearest whole number of periods of the sine, at least one: a part of a
    period would leave fringes."""
    return max(1, round(average_s / dither.period_s)) * dither.period_s


@contextmanager
def dithering(
    stage: Stage, amplitude_um: float = DITHER_UM, frequency_hz: float = DITHER_HZ
) -> Iterator[Dither]:
    """Shake chip z around where the stage is, for as long as the block runs.

    Starting and stopping take 0.7 s together. Nothing else may move the stage inside the block.
    The simulated stage does not move by itself: `_along_the_sine` steps it through the sine instead.
    """
    held = stage.position
    dither = plan_dither(getattr(held, Z_STAGE), amplitude_um, frequency_hz, getattr(stage.travel, Z_STAGE))
    if stage.describe()["simulated"]:
        yield dither
        return
    # The stage interface of the core has no waveform yet, so this reaches into its Kinesis channel
    channel = stage._channels[Position._fields.index(Z_STAGE)]
    try:
        _play(channel, dither, getattr(stage.travel, Z_STAGE))
        time.sleep(5 * LAG_S)  # the motion has grown to its full size
        yield dither
    finally:
        channel.StopLUTwave()  # the controller goes back to the position it held before
        time.sleep(5 * LAG_S)
        _settle(stage, held)


def _play(channel: Any, dither: Dither, travel_um: float) -> None:
    """Load one period into the controller's waveform table and play it over and over."""
    api = _kinesis()
    # Kinesis takes the values as volts of the maximum output; in closed loop the controller reads
    # that fraction of full scale as a fraction of the travel
    volts_per_um = _to_float(channel.GetMaxOutputVoltage()) / travel_um
    for index, position in enumerate(waveform(dither)):
        channel.SetLUTwaveSample(api.Int16(index), api.Decimal(float(position * volts_per_um)))
    parameters = api.LUTWaveParameters()
    parameters.Mode = api.LUTWaveParameters.PiezoOutputLUTModes.Continuous
    parameters.CycleLength = api.Int16(dither.values)
    parameters.NumberOfCycles = api.UInt32(1)  # ignored when continuous
    parameters.LUTValDelay = api.UInt32(1)  # ms asked for; it plays VALUE_S
    parameters.PreCycleDelay = parameters.PostCycleDelay = api.UInt32(0)
    channel.SetLUTwaveParams(parameters)
    channel.StartLUTwave()


def _kinesis() -> SimpleNamespace:
    """The .NET types of the waveform table; the stage has loaded their assemblies."""
    from System import Decimal, Int16, UInt32
    from Thorlabs.MotionControl.GenericPiezoCLI.ControlParameters import LUTWaveParameters

    return SimpleNamespace(Decimal=Decimal, Int16=Int16, UInt32=UInt32, LUTWaveParameters=LUTWaveParameters)


def _settle(stage: Stage, held: Position, tolerance_um: float = 0.03, timeout_s: float = 1.5) -> None:
    """Wait until chip z reads what it read before the sine; move it there if the controller did not."""
    deadline = time.monotonic() + timeout_s
    while abs(getattr(stage.position, Z_STAGE) - getattr(held, Z_STAGE)) > tolerance_um:
        if time.monotonic() > deadline:
            stage.move_to(held)
            return
        time.sleep(0.05)


def check_dither(
    stage: Stage, amplitude_um: float = DITHER_UM, frequency_hz: float = DITHER_HZ, seconds: float = 20.0
) -> float:
    """Shake chip z for `seconds` and return the motion its own sensor sees, relative to the motion wanted.

    A sine read at random moments spreads by amplitude / sqrt(2). The times of the readings are not
    used: the controller reports a position only every 0.1 s, at times known to a few ms. 20 s give
    about 2.5%; the fringes themselves are the finer check (`z_scan`).
    """
    with dithering(stage, amplitude_um, frequency_hz) as dither:
        if stage.describe()["simulated"]:
            print("The simulated stage has no sensor to check the motion with")
            return math.nan
        readings: list[float] = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            value = getattr(stage.position, Z_STAGE)
            if not readings or value != readings[-1]:  # the same value again is the same report
                readings.append(value)
            time.sleep(0.02)
    measured = math.sqrt(2) * float(np.std(readings))
    error = measured * 0.354 / math.sqrt(len(readings))  # of the spread of a sine read at random phases
    print(
        f"Chip z at {dither.frequency_hz:.1f} Hz, asked ±{dither.demand_um:.2f} um: moved ±{measured:.3f} ± {error:.3f} um "
        f"around {np.mean(readings):.3f} um ({len(readings)} readings); wanted ±{dither.amplitude_um:.3f} um "
        f"around {dither.center_um:.3f} um"
    )
    return measured / dither.amplitude_um


# --- Simulation ------------------------------------------------------------------------------------


def _along_the_sine(stage: Stage, dither: Dither, read: Callable[[], T]) -> list[T]:
    """For the simulated stage, which stands still: `read` at PHASES points of the sine, then go back."""
    start = stage.position
    try:
        results = []
        for phase in (np.arange(PHASES) + 0.5) / PHASES:
            stage.move_to(shift_z(start, dither.amplitude_um * math.sin(2 * math.pi * phase)))
            results.append(read())
        return results
    finally:
        stage.move_to(start)


def average(readings: Sequence[Reading]) -> Reading:
    """Readings of equal length as one."""
    return Reading(
        x=float(np.mean([r.x for r in readings])),
        y=float(np.mean([r.y for r in readings])),
        r_std=float(np.sqrt(np.mean([r.r_std**2 for r in readings]))),
        reference_hz=float(np.mean([r.reference_hz for r in readings])),
        overload=any(r.overload for r in readings),
    )


# --- Manual scan -----------------------------------------------------------------------------------


class DitherScan(ManualScan):
    """A manual scan that shakes chip z during each reading; between the clicks the stage holds still,
    so that an alignment in between works as usual."""

    def __init__(
        self,
        lockin: LockIn,
        stage: Stage | None,
        settings: ManualSettings,
        amplitude_um: float = DITHER_UM,
        frequency_hz: float = DITHER_HZ,
        *,
        store: dm.Store | None = None,
        show: bool = True,
    ) -> None:
        if stage is None or not settings.use_lockin:
            raise ValueError("The dither needs the stage and use_lockin=True")
        # Fails now instead of at the first click
        plan_dither(getattr(stage.position, Z_STAGE), amplitude_um, frequency_hz, getattr(stage.travel, Z_STAGE))
        super().__init__(lockin, stage, settings, store=store, show=show)
        self.amplitude_um, self.frequency_hz = amplitude_um, frequency_hz
        self.dither: Dither | None = None  # of the last reading

    def _read(self) -> LockInPoint:
        with dithering(self.stage, self.amplitude_um, self.frequency_hz) as dither:
            self.dither = dither
            if self.simulated:
                readings, monitors = zip(*_along_the_sine(self.stage, dither, self._simulated_read))
                reading, monitor = average(readings), np.concatenate(monitors)
            else:  # waits for the lock-in to settle first, then averages
                reading, monitor = read_lockin(self.lockin, whole_periods(self.settings.average_time_s, dither))
        return LockInPoint(
            **self._current(monitor),
            x=reading.x,
            y=reading.y,
            r=reading.r,
            phase_deg=reading.phase_deg,
            r_std=reading.r_std,
            reference_hz=reading.reference_hz,
            overload=int(reading.overload),
        )

    def _metadata(self) -> dict[str, Any]:
        meta = super()._metadata()
        if self.dither is not None:
            meta["scan"]["average_time_s"] = whole_periods(self.settings.average_time_s, self.dither)
            meta["scan"]["dither"] = _describe(self.dither)
        return meta


def resume_or_start_dither(
    previous: ManualScan | None,
    lockin: LockIn,
    stage: Stage | None,
    settings: ManualSettings,
    amplitude_um: float = DITHER_UM,
    frequency_hz: float = DITHER_HZ,
) -> ManualScan:
    """Like `resume_or_start`, with the dither: rerunning the cell never ends a run."""
    if isinstance(previous, DitherScan) and previous.points and not previous.finished:
        return resume_or_start(previous, lockin, stage, settings)
    return DitherScan(lockin, stage, settings, amplitude_um, frequency_hz)


def _describe(dither: Dither) -> dict[str, Any]:
    return asdict(dither) | {
        "axis": f"chip z (stage {Z_STAGE}), a sine played by the controller during each reading",
        "controller_lag_s": LAG_S,
    }


# --- Scan along chip z -----------------------------------------------------------------------------


@dataclass
class ZScan:
    """R along chip z at a fixed laser current, plain and with chip z shaken, read one after the other."""

    offsets_um: np.ndarray  # chip z from the start
    plain: list[Reading]
    shaken: list[Reading]
    dither: Dither  # at the last point
    period_um: float  # of the fringes in the plain curve
    fringes: float  # their amplitude, relative to R
    left: float  # what is left of them when shaken: positive in phase with them, negative opposite
    error: float  # of both amplitudes
    entry: dm.Entry | None = None

    def __str__(self) -> str:
        text = (
            f"Fringes along chip z: {100 * self.fringes:.2f} ± {100 * self.error:.2f}% of R, period {self.period_um:.2f} um. "
            f"Shaken by ±{self.dither.amplitude_um:.3f} um at {self.dither.frequency_hz:.1f} Hz: "
            f"{100 * self.left:+.2f} ± {100 * self.error:.2f}% left"
        )
        if abs(self.left) > 3 * self.error and self.fringes > 5 * self.error:
            # near its zero J0 falls by 0.52 per unit of 2 pi amplitude / period
            off = -self.left / self.fringes / (0.519 * J0_ZERO)
            text += (
                f". The motion is about {100 * abs(off):.0f}% too {'large' if off > 0 else 'small'}: "
                f"try amplitude_um={self.dither.amplitude_um / (1 + off):.3f}"
            )
        return text


def fit_fringes(z_um: np.ndarray, r: np.ndarray, periods_um: Sequence[float]) -> tuple[float, float, float, float]:
    """Amplitude (relative to the mean of R), its error, phase and period of a sine on a quadratic
    baseline, for the period of `periods_um` that fits best."""
    z, best = z_um - z_um.mean(), None
    for period in periods_um:
        phase = 2 * np.pi * z / period
        basis = np.c_[np.ones_like(z), z, z**2, np.cos(phase), np.sin(phase)]
        c, *_ = np.linalg.lstsq(basis, r, rcond=None)
        left = float(np.sum((r - basis @ c) ** 2))
        if best is None or left < best[0]:
            best = (left, period, basis, c)
    left, period, basis, c = best
    variance = left / max(len(z) - 5, 1) * np.linalg.inv(basis.T @ basis)[3:, 3:]
    mean = float(np.mean(r))
    return float(np.hypot(*c[3:])) / mean, float(np.sqrt(np.trace(variance) / 2)) / mean, float(np.arctan2(c[4], c[3])), float(period)


def z_scan(
    lockin: LockIn,
    stage: Stage,
    *,
    sample: str,
    span_um: float = 3.0,
    points: int = 25,
    average_time_s: float = 1.0,
    amplitude_um: float = DITHER_UM,
    frequency_hz: float = DITHER_HZ,
    name: str = "",
    tags: str = "",
    notes: str = "",
    store: dm.Store | None = None,
) -> ZScan:
    """Test of the dither without touching the laser: R along chip z, from the start - span/2 to
    + span/2, each point read plain and then with chip z shaken.

    The plain curve shows the fringes of the stray beam (period 1.49 um); shaken with the right
    amplitude it is flat. The stage returns to the start; the stop button ends the scan early.
    Saved as an entry.
    """
    simulated = bool(lockin.describe()["simulated"])
    offsets = np.linspace(-span_um / 2, span_um / 2, points)
    start, started = stage.position, timestamp()
    for end in (offsets[0], offsets[-1]):  # fails before anything moves
        plan_dither(getattr(start, Z_STAGE) + end, amplitude_um, frequency_hz, getattr(stage.travel, Z_STAGE))
    name = name or f"{sample} fringes along chip z, plain and shaken"
    plot = HeightsPlot(
        title=name + " (simulated)" * simulated,
        signal_label=plotting.SIGNAL,
        unit=lockin.settings.unit,
        labels=(f"chip z shaken by ±{amplitude_um:.2f} µm", "plain"),
        x_label="Chip z from the start [µm]",
    )
    plot.axes[0].xaxis.set_major_locator(MultipleLocator(0.5))
    plain: list[Reading] = []
    shaken: list[Reading] = []
    status, dither = "complete", None
    try:
        for offset in offsets:
            stage.move_to(shift_z(start, offset))
            still = lockin.read(average_time_s, settle=True)
            with dithering(stage, amplitude_um, frequency_hz) as dither:
                if simulated:
                    part = lambda: lockin.read(average_time_s / PHASES, settle=True)  # noqa: E731
                    moving = average(_along_the_sine(stage, dither, part))
                else:
                    moving = lockin.read(whole_periods(average_time_s, dither), settle=True)
            plain.append(still)
            shaken.append(moving)
            plot.middle.append((float(offset), still.r))
            plot.add(float(offset), moving.r)
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        stage.move_to(start)
    if len(plain) < 8:
        raise RuntimeError(f"Only {len(plain)} points: too few for a fit, nothing saved")
    z = offsets[: len(plain)]
    r_plain, r_shaken = (np.array([r.r for r in readings]) for readings in (plain, shaken))
    fringes, error, phase, period = fit_fringes(z, r_plain, np.arange(1.2, 1.805, 0.005))
    left, _, phase_left, _ = fit_fringes(z, r_shaken, [period])
    scan = ZScan(z, plain, shaken, dither, period, fringes, left * math.cos(phase_left - phase), error)
    plot.redraw(wait=True)
    print(scan)
    columns = {"offset_um": z, "stage_um": getattr(start, Z_STAGE) + z}
    for suffix, readings in (("", plain), ("_shaken", shaken)):
        for key in ("x", "y", "r", "r_std"):
            columns[key + suffix] = [getattr(r, key) for r in readings]
    columns["overload"] = [int(a.overload or b.overload) for a, b in zip(plain, shaken)]
    scan.entry = (store or dm.store()).save(
        name,
        {"z_scan.csv": columns},
        meta={
            "sample": sample,
            "status": status,
            "simulated": simulated,
            "started": started,
            "finished": timestamp(),
            "scan": {
                "axis": f"chip z (stage {Z_STAGE})",
                "start_um": start._asdict(),
                "span_um": span_um,
                "points": len(z),
                "average_time_s": average_time_s,
                "laser": "current held by hand",
                "columns": "x, y, r: the stage at rest; *_shaken: read right after, with chip z shaken",
            },
            "dither": _describe(dither),
            "fringes": {"period_um": period, "amplitude": fringes, "left_when_shaken": scan.left, "error": error},
            "lockin": asdict(lockin.settings),
            "signal_unit": f"{lockin.settings.unit} rms",
            "instruments": {"lockin": lockin.describe(), "stage": stage.describe()},
        },
        tags=["height-scan", "fringes", "dither", tags] + ["simulated"] * simulated,
        notes=notes,
        priority=-1 if simulated else 0,  # simulated runs are hidden
        preview=plot.png(),
    )
    print(f"Saved as {scan.entry.id}: {scan.entry.name}")
    return scan
