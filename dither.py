"""Test phase: shake chip z during a scan, so that the fringes of the objective's stray beam average
away. Uses the core modules, changes none.

The fringes move by one period when the chip moves 1.49 um along z (stage x). A sine of amplitude
0.570 um averages them to zero (first zero of the Bessel function J0), if a reading spans whole
periods of the sine.

The BPC303 plays the sine itself, in closed loop, and the stage follows it as asked. What is slow
is only what the controller reports: its position and voltage are smoothed with a time constant of
60 ms, so at 18 Hz it reports 15% of the real motion. (Until 27 Dec that was taken for a lag of the
stage, and a sine of +-3.9 um was asked for +-0.57 um: the light showed that chip z then really
moved about +-3.9 um.) The voltage is also reported only up to 75 V, although the amplifier goes
higher when a position needs it, so the top of the sine is kept below 75 V here.

- `start_dither`, `stop_dither`: the sine, until it is stopped or anything moves or closes the stage.
- `check_dither`: the size of the sine as the controller reports it.
- `DitherScan`: a manual scan with chip z shaken from its first point until Finish.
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
import ipywidgets as widgets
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
READOUT_LAG_S = 0.060  # time constant with which the BPC303 smooths the position it reports
VALUE_S = 1.05e-3  # how long one value of its waveform plays when 1 ms is asked
MAX_VALUES = 7999  # in its waveform table
VOLTS_PER_UM = 6.0  # the most the piezo needs to follow the sine (4.0 at rest, 4.9 at 2 Hz)
PHASES = 8  # points of the sine at which the simulated stage is read
GUARDED = ("move_to", "close")  # of the stage: both stop the sine first
T = TypeVar("T")


@dataclass(frozen=True)
class Dither:
    center_um: float  # of the stage axis that moves chip z
    amplitude_um: float
    frequency_hz: float  # as played
    values: int  # in one period of the waveform

    @property
    def period_s(self) -> float:
        return 1 / self.frequency_hz


def plan_dither(
    center_um: float, amplitude_um: float = DITHER_UM, frequency_hz: float = DITHER_HZ, travel_um: float = 20.0
) -> Dither:
    """The sine to play; fails if it does not fit the travel."""
    if amplitude_um <= 0 or not 1 <= frequency_hz <= 20:
        raise ValueError("The amplitude must be positive, the frequency 1 to 20 Hz (tested up to 18 Hz)")
    values = round(1 / (frequency_hz * VALUE_S))
    if values > MAX_VALUES or center_um - amplitude_um < 0 or center_um + amplitude_um > travel_um:
        raise ValueError(
            f"A sine of ±{amplitude_um:.2f} um around {center_um:.2f} um does not fit the travel of 0-{travel_um:.0f} um"
        )
    return Dither(center_um, amplitude_um, 1 / (values * VALUE_S), values)


def waveform(dither: Dither) -> np.ndarray:
    """One period of the positions to play [um], starting at the center."""
    return dither.center_um + dither.amplitude_um * np.sin(2 * np.pi * np.arange(dither.values) / dither.values)


def whole_periods(average_s: float, dither: Dither) -> float:
    """`average_s` as the nearest whole number of periods of the sine, at least one: a part of a
    period would leave fringes."""
    return max(1, round(average_s / dither.period_s)) * dither.period_s


def playing(stage: Stage) -> Dither | None:
    """The sine started on this stage and not stopped since."""
    return vars(stage).get("_dither")


def start_dither(stage: Stage, amplitude_um: float = DITHER_UM, frequency_hz: float = DITHER_HZ) -> Dither:
    """Shake chip z around where the stage is, until `stop_dither`.

    Anything that moves the stage (an alignment) or closes it stops the sine first. The stage of
    the core knows no waveform, so `move_to` and `close` of this one stage object are wrapped while
    the sine plays: the controller itself would put a move off until the sine stops, and go on
    playing after a disconnect. The simulated stage does not move by itself: `_along_the_sine`
    steps it through the sine instead.
    """
    if playing(stage):
        stop_dither(stage)
    held = stage.position
    dither = plan_dither(getattr(held, Z_STAGE), amplitude_um, frequency_hz, getattr(stage.travel, Z_STAGE))
    if not stage.describe()["simulated"]:
        channel = _z_channel(stage)
        try:
            _play(channel, dither, getattr(stage.travel, Z_STAGE))
        except Exception:
            channel.StopLUTwave()
            raise
    vars(stage)["_dither"], vars(stage)["_held"] = dither, held
    for name in GUARDED:
        setattr(stage, name, _stops_first(stage, getattr(stage, name)))
    return dither


def stop_dither(stage: Stage) -> None:
    """Stop the sine: the controller goes back to the position it held before. Also stops one left
    playing by a session that ended without stopping it."""
    dither, held = vars(stage).pop("_dither", None), vars(stage).pop("_held", None)
    for name in GUARDED:
        vars(stage).pop(name, None)
    if stage.describe()["simulated"]:
        return
    _z_channel(stage).StopLUTwave()
    time.sleep(5 * READOUT_LAG_S)  # until the position it reports has followed
    if dither is not None:
        _settle(stage, held)


@contextmanager
def dithering(
    stage: Stage, amplitude_um: float = DITHER_UM, frequency_hz: float = DITHER_HZ
) -> Iterator[Dither]:
    """Shake chip z for as long as the block runs."""
    dither = start_dither(stage, amplitude_um, frequency_hz)
    try:
        yield dither
    finally:
        stop_dither(stage)


def _stops_first(stage: Stage, method: Callable[..., T]) -> Callable[..., T]:
    def guarded(*args: Any, **kwargs: Any) -> T:
        stop_dither(stage)
        return method(*args, **kwargs)

    return guarded


def _z_channel(stage: Stage) -> Any:
    """The Kinesis channel of the axis that moves chip z: the stage interface has no waveform yet."""
    return stage._channels[Position._fields.index(Z_STAGE)]


def _play(channel: Any, dither: Dither, travel_um: float) -> None:
    """Load one period into the controller's waveform table and play it over and over."""
    api = _kinesis()
    limit = _to_float(channel.GetMaxOutputVoltage())
    top = _to_float(channel.GetOutputVoltage()) + VOLTS_PER_UM * dither.amplitude_um
    if top > limit:
        raise ValueError(
            f"The top of the sine would need about {top:.0f} V, more than the {limit:.0f} V of the piezo: "
            f"lower chip z by {(top - limit) / 4:.1f} um or more"
        )
    # Kinesis takes the values as volts of the maximum output; in closed loop the controller reads
    # that fraction of full scale as a fraction of the travel
    volts_per_um = limit / travel_um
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
    """Play the sine for `seconds` and return its size as the controller reports it, relative to the
    size asked.

    The reported position is smoothed (READOUT_LAG_S), which is undone here; a sine read at random
    moments spreads by amplitude / sqrt(2). 20 s give about 2.5%. This shows that the sine plays at
    the size asked, not that chip z follows it: that is seen in the light (`z_scan`).
    """
    with dithering(stage, amplitude_um, frequency_hz) as dither:
        if stage.describe()["simulated"]:
            print("The simulated stage has no sensor to check the motion with")
            return math.nan
        time.sleep(5 * READOUT_LAG_S)  # until the reported motion has grown to its full size
        readings: list[float] = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            value = getattr(stage.position, Z_STAGE)
            if not readings or value != readings[-1]:  # the same value again is the same report
                readings.append(value)
            time.sleep(0.02)
    reported = math.sqrt(2) * float(np.std(readings))
    smoothing = math.hypot(1, 2 * math.pi * dither.frequency_hz * READOUT_LAG_S)
    measured = reported * smoothing
    error = measured * 0.354 / math.sqrt(len(readings))  # of the spread of a sine read at random phases
    print(
        f"Chip z at {dither.frequency_hz:.1f} Hz: reported ±{reported:.3f} um, {100 / smoothing:.0f}% of the motion, "
        f"so ±{measured:.3f} ± {error:.3f} um around {np.mean(readings):.3f} um ({len(readings)} readings); "
        f"asked ±{dither.amplitude_um:.3f} um around {dither.center_um:.3f} um"
    )
    return measured / dither.amplitude_um


# --- Simulation ------------------------------------------------------------------------------------


def _along_the_sine(stage: Stage, dither: Dither, read: Callable[[], T]) -> list[T]:
    """For the simulated stage, which stands still: `read` at PHASES points of the sine, then go back."""
    move = type(stage).move_to  # not `stage.move_to`, which stops the sine first
    start = stage.position._replace(**{Z_STAGE: dither.center_um})
    try:
        results = []
        for phase in (np.arange(PHASES) + 0.5) / PHASES:
            move(stage, shift_z(start, dither.amplitude_um * math.sin(2 * math.pi * phase)))
            results.append(read())
        return results
    finally:
        move(stage, start)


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
    """A manual scan with chip z shaken from its first point until Finish, so that a click takes as
    long as in the plain scan. Anything that moves the stage in between, such as an alignment,
    stops the sine; the next point starts it again where the stage then is."""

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
        stop_dither(stage)  # of a scan left open, or of a session that ended without stopping it
        # Fails now instead of at the first click
        plan_dither(getattr(stage.position, Z_STAGE), amplitude_um, frequency_hz, getattr(stage.travel, Z_STAGE))
        super().__init__(lockin, stage, settings, store=store, show=show)
        self.amplitude_um, self.frequency_hz = amplitude_um, frequency_hz
        self.dither: Dither | None = None  # of the last reading
        note = widgets.Label(f"Chip z shakes by ±{amplitude_um:.2f} µm from the first point until Finish.")
        self.controls.children = (*self.controls.children[:2], note, *self.controls.children[2:])

    def _read(self) -> LockInPoint:
        dither = playing(self.stage)
        if dither is None:  # the first point, or something has moved the stage since the last one
            dither = start_dither(self.stage, self.amplitude_um, self.frequency_hz)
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

    def finish(self) -> dm.Entry | None:
        if not self.finished and self.stage is not None:
            stop_dither(self.stage)
        return super().finish()

    def _metadata(self) -> dict[str, Any]:
        meta = super()._metadata()
        if self.dither is not None:
            meta["stage_position_um"][Z_STAGE] = self.dither.center_um  # the position read swings with the sine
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
    return asdict(dither) | {"axis": f"chip z (stage {Z_STAGE}), a sine played by the controller in closed loop"}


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
        if abs(self.left) > 0.5 * self.fringes > 3 * self.error:
            text += ". The shaking hardly changes the fringes: chip z does not move as asked"
        elif abs(self.left) > 3 * self.error and self.fringes > 5 * self.error:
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
    stop_dither(stage)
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
