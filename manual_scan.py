"""Manual scan, until the laser has a driver: the laser current is set by hand, one point per click.

The current is read from the laser's monitor on Aux Input 1 of the MFLI, over the same samples as
the signal. Every point is written at once into a datman draft, so the points survive if the kernel
dies (`datman drafts --seal ID` keeps them); "Finish" seals the draft as one entry.
"""

import csv
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import datman as dm
import ipywidgets as widgets
import numpy as np
from IPython.display import Image, display

from fringes import DITHER_HZ, Z_STAGE, at_heights, combine
from instruments.lockin import MFLI, LockIn, Reading, average_samples
from instruments.stage import Dither, Position, Stage
import plotting  # plotting.SIGNAL is looked up when used, so a reload in any order works
from plotting import ManualScanPlot, shown_width, si
from storage import TABLE, attach, timestamp

SCOPE_RATE_HZ = 60e6
SCOPE_LENGTH = 16384  # samples of one scope record
MAX_VOLTAGE_AVERAGE_S = SCOPE_LENGTH * 2**15 / SCOPE_RATE_HZ  # at the slowest scope rate: 8.9 s


@dataclass(frozen=True)
class ManualSettings:
    sample: str
    name: str = ""  # one line, as in a lab book; empty: "<sample> manual scan"
    tags: str = ""  # what belongs together, comma-separated
    notes: str = ""
    use_lockin: bool = True  # False: average of the voltage input itself, like a DAQ
    average_time_s: float = 1.0  # for both the signal and the laser current
    monitor_ma_per_v: float = -100.0  # current monitor on Aux Input 1
    # Two cures for the fringes of the objective's stray beam (fringes.py), one at a time.
    # Above 0: every point is read at chip z - step, z and z + step (stage x) and X and Y are
    # averaged 1:2:1 (0.75: fringes.HEIGHT_STEP_UM); each point takes three lock-in readings
    height_step_um: float = 0.0
    # Above 0: chip z is shaken as a sine of this amplitude while every point is read, at no cost
    # in time (0.57: fringes.DITHER_UM, once dither_speed_test has shown the stage follows)
    dither_um: float = 0.0
    dither_hz: float = DITHER_HZ

    def __post_init__(self) -> None:
        if self.average_time_s <= 0:
            raise ValueError("average_time_s must be positive")
        if self.height_step_um < 0 or (self.height_step_um and not self.use_lockin):
            raise ValueError("height_step_um must be 0 or positive, and needs use_lockin=True")
        if self.dither_um < 0 or (self.dither_um and self.height_step_um):
            raise ValueError("dither_um must be 0 or positive, and not with height_step_um")
        if not self.use_lockin and self.average_time_s > MAX_VOLTAGE_AVERAGE_S:
            raise ValueError(
                f"average_time_s can be at most {MAX_VOLTAGE_AVERAGE_S:.1f} s without the lock-in"
            )

    @property
    def entry_name(self) -> str:
        """Name of the datman entry, also the title of the plot."""
        return self.name or f"{self.sample} manual scan"

    @property
    def signal(self) -> tuple[str, str]:
        """Column of the signal and its axis label."""
        return ("r", plotting.SIGNAL) if self.use_lockin else ("voltage_v", "Voltage input")


@dataclass(frozen=True)
class ManualPoint:
    time_s: float  # since the scan was started
    current_ma: float
    current_std_ma: float  # spread of the samples: about 0.1 at rest, more if the knob moved
    monitor_v: float  # average of Aux Input 1, before scaling


@dataclass(frozen=True)
class LockInPoint(ManualPoint):
    x: float
    y: float
    r: float
    phase_deg: float
    r_std: float
    reference_hz: float
    overload: int


@dataclass(frozen=True)
class HeightsPoint(LockInPoint):
    """X, Y and R of the 1:2:1 average over three heights; R of each height as well."""

    r_minus: float  # at chip z - step
    r_center: float  # at chip z: what a reading without the cure gives
    r_plus: float
    stage_z_um: float  # stage position along chip z, at the middle height


@dataclass(frozen=True)
class VoltagePoint(ManualPoint):
    voltage_v: float
    voltage_std_v: float  # spread of the samples, not the error of the mean
    input_range_v: float | None
    overload: int


class ManualScan:
    """Buttons in the notebook: "Read point" reads and saves one point, "Finish" seals the run."""

    def __init__(
        self,
        lockin: LockIn,
        stage: Stage | None,
        settings: ManualSettings,
        *,
        store: dm.Store | None = None,
        show: bool = True,
    ) -> None:
        self.lockin, self.stage, self.settings = lockin, stage, settings
        self.points: list[LockInPoint | VoltagePoint] = []
        self.draft: dm.Draft | None = None  # started with the first point
        self.center: Position | None = None  # of the three heights: the stage position at the first point
        self.dither: Dither | None = None  # as played, once started
        self.entry: dm.Entry | None = None
        self.finished = False
        self.simulated = bool(lockin.describe()["simulated"])
        if (settings.height_step_um or settings.dither_um) and stage is None:
            raise ValueError("height_step_um and dither_um need the stage: connect it in the Connect cell")
        self._store = store if store is not None else dm.store()
        self._started, self._clock = timestamp(), time.monotonic()
        self.plot = new_plot(settings, lockin.settings.unit, note=" (simulated)" if self.simulated else "")
        self._read_button = widgets.Button(description="Read point", button_style="primary")
        self._finish_button = widgets.Button(description="Finish")
        self._status = widgets.Label("No points yet")
        self._read_button.on_click(lambda _: self._on_read())
        self._finish_button.on_click(lambda _: self.finish())
        self.controls = widgets.VBox(
            [widgets.HBox([self._read_button, self._finish_button]), self._status, self.plot.image]
        )
        if not settings.use_lockin and not self.simulated:
            set_up_voltage_input(lockin, settings.average_time_s)
        if show:
            display(self.controls)

    def read_point(self) -> LockInPoint | VoltagePoint:
        """Read one point and save it in the draft; the plot follows in the background."""
        if self.finished:
            raise RuntimeError("This scan is finished: rerun the cell to start a new one")
        point = self._read()
        self._save(point)
        signal, _ = self.settings.signal
        self.plot.add(point.current_ma, getattr(point, signal), getattr(point, "r_center", None))
        return point

    def finish(self) -> dm.Entry | None:
        """Seal the points as one entry; None without points. Calling it again changes nothing."""
        if self.finished:
            return self.entry
        self.finished = self._read_button.disabled = self._finish_button.disabled = True
        if self.dither is not None and self.stage.dither is not None:
            self.stage.stop_dither()
        if self.draft is None:
            self._status.value = "Finished without points: nothing saved"
            return None
        try:
            self.draft.preview(self.plot.png())
            self.entry = self.draft.seal()
        except Exception as error:
            self._status.value = (
                f"Not sealed ({error}). `datman drafts --seal {self.draft.id}` keeps the points"
            )
            raise
        message = f"Saved {len(self.points)} points as {self.entry.id}: {self.entry.name}"
        self._status.value = message
        print(message)
        return self.entry

    def attach(self, *files: str | Path, screenshot: bool = False, notes: str = "") -> None:
        """Keep files, or the screenshot in the clipboard, with this run: in the run itself until
        it is finished, after that as an entry of their own that the run's notes point to."""
        if self.draft is None:
            raise RuntimeError("No points yet: read a point first")
        attach(self.entry or self.draft, *files, screenshot=screenshot, notes=notes, store=self._store)

    def _on_read(self) -> None:
        self._read_button.disabled = True
        self._status.value = "Reading..."
        try:
            point = self.read_point()
            signal, label = self.settings.signal
            value = si(getattr(point, signal), self.lockin.settings.unit)
            last = f"{point.current_ma:.3f} mA, {label} = {value}"
            if isinstance(point, HeightsPoint):
                last += f" (at z alone {si(point.r_center, self.lockin.settings.unit)})"
            message = f"{len(self.points)} points. Last: {last}"
            if point.overload:
                message += ", INPUT OVERLOAD"
            if point.current_ma < -1:
                message += ", NEGATIVE CURRENT: check the sign of monitor_ma_per_v"
            self._status.value = f"{message}. Draft {self.draft.id}"
        except Exception as error:  # errors in a click are otherwise easy to miss
            self._status.value = f"{type(error).__name__}: {error}"
        finally:
            self._read_button.disabled = self.finished

    def _read(self) -> LockInPoint | VoltagePoint:
        average_s = self.settings.average_time_s
        if self.settings.height_step_um:
            return self._read_heights()
        if self.settings.dither_um:
            self._keep_dithering()
        if self.settings.use_lockin:
            if self.simulated:
                reading, monitor = self._simulated_read()
            else:
                reading, monitor = read_lockin(self.lockin, average_s)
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
        if self.simulated:
            reading, monitor = self._simulated_read()
            voltage = np.array([reading.r])
        else:
            voltage, monitor = read_voltage(self.lockin, average_s)
        return VoltagePoint(
            **self._current(monitor),
            voltage_v=float(voltage.mean()),
            voltage_std_v=float(voltage.std()),
            input_range_v=self.lockin.settings.input_range,
            overload=int(not self.simulated and self.lockin._overloaded()),
        )

    def _read_heights(self) -> HeightsPoint:
        """Three lock-in readings, at chip z - step, z and z + step, and their 1:2:1 average."""
        if self.simulated:
            read = self._simulated_read
        else:
            read = lambda: read_lockin(self.lockin, self.settings.average_time_s)  # noqa: E731
        if self.center is None:
            self.center = self.stage.position
        heights = at_heights(self.stage, self.settings.height_step_um, read, self.center)
        readings = [reading for _, (reading, _) in heights]
        reading = combine(readings)
        return HeightsPoint(
            **self._current(np.concatenate([monitor for _, (_, monitor) in heights])),
            x=reading.x,
            y=reading.y,
            r=reading.r,
            phase_deg=reading.phase_deg,
            r_std=reading.r_std,
            reference_hz=reading.reference_hz,
            overload=int(reading.overload),
            r_minus=readings[0].r,
            r_center=readings[1].r,
            r_plus=readings[2].r,
            stage_z_um=heights[1][0],
        )

    def _keep_dithering(self) -> None:
        """Start the dither around where the stage is, or again if a move (alignment) stopped it.

        Reading the lock-in waits for it to settle first, which also lets the sine run in.
        """
        running = self.stage.dither
        if running is None or running != self.dither:  # stopped, or another one (a test) runs
            center = running.center_um if running is not None else None
            self.dither = self.stage.start_dither(
                Z_STAGE, self.settings.dither_um, self.settings.dither_hz, center_um=center
            )

    def _simulated_read(self) -> tuple[Reading, np.ndarray]:
        """The simulated lock-in, while the knob turns 0.5 mA per point from 20 mA."""
        current_ma = 20 + 0.5 * len(self.points)
        reading = self.lockin.read(self.settings.average_time_s, settle=True)
        return reading, np.array([current_ma / self.settings.monitor_ma_per_v])

    def _current(self, monitor: np.ndarray) -> dict[str, float]:
        scale = self.settings.monitor_ma_per_v
        return {
            "time_s": time.monotonic() - self._clock,
            "current_ma": float(monitor.mean()) * scale,
            "current_std_ma": float(monitor.std()) * abs(scale),
            "monitor_v": float(monitor.mean()),
        }

    def _save(self, point: LockInPoint | VoltagePoint) -> None:
        if self.draft is None:
            self.draft = self._store.new(
                self.settings.entry_name,
                tags=["manual-scan", self.settings.tags] + ["simulated"] * self.simulated,
                notes=self.settings.notes,
                priority=-1 if self.simulated else 0,  # simulated runs are hidden
            )
        _append_row(self.draft.path(TABLE), asdict(point))
        self.points.append(point)
        self.draft.meta = self._metadata()
        self.draft.checkpoint()  # the metadata on disk, before the plot

    def _metadata(self) -> dict[str, Any]:
        settings, lockin, stage = self.settings, self.lockin, self.stage
        devices = {"lockin": lockin.describe()} | ({"stage": stage.describe()} if stage else {})
        return {
            "sample": settings.sample,
            "status": "manual",
            "simulated": self.simulated,
            "started": self._started,
            "finished": timestamp(),
            "scan": {
                "laser": "current tuned by hand, read from its monitor on Aux Input 1",
                "readout": (
                    "lock-in" if settings.use_lockin else "average of the voltage input, no lock-in"
                ),
                "monitor_ma_per_v": settings.monitor_ma_per_v,
                "average_time_s": settings.average_time_s,
                "height_step_um": settings.height_step_um,
                "dither_um": settings.dither_um,
                "heights": (
                    f"X and Y averaged 1:2:1 over chip z - step, z, z + step (stage {Z_STAGE}); "
                    "R of each height in r_minus, r_center, r_plus"
                    if settings.height_step_um
                    else "one height"
                ),
            },
            "lockin": asdict(lockin.settings),
            "signal_unit": f"{lockin.settings.unit} rms" if settings.use_lockin else "V",
            "stage_position_um": stage.position._asdict() if stage else None,
            "height_center_um": self.center._asdict() if self.center else None,  # held for every point
            "dither": self.dither._asdict() | {"axis": f"chip z (stage {Z_STAGE})"} if self.dither else None,
            "instruments": devices,
            "points": len(self.points),
            "overloaded_points": sum(point.overload for point in self.points),
        }


def resume_or_start(
    previous: "ManualScan | None", lockin: LockIn, stage: Stage | None, settings: ManualSettings
) -> "ManualScan":
    """The open scan if there is one, else a new scan: rerunning the cell never ends a run.

    A scan ends only with its Finish button (or `manual.finish()`).
    """
    if isinstance(previous, ManualScan) and not previous.finished and previous.points:
        if previous.lockin is not lockin or previous.stage is not stage:  # reconnected since
            if previous.stage is not stage:
                previous.center = None  # closing the stage zeroed it: start from where it is now
            previous.lockin, previous.stage = lockin, stage
            if not previous.settings.use_lockin and not previous.simulated:
                set_up_voltage_input(lockin, previous.settings.average_time_s)
        display(previous.controls)
        changed = " The changed settings apply after Finish." if settings != previous.settings else ""
        print(
            f"Continuing the open scan: {len(previous.points)} points in draft {previous.draft.id}. "
            f"Click Finish to start a new one.{changed}"
        )
        return previous
    return ManualScan(lockin, stage, settings)


def new_plot(settings: ManualSettings, unit: str, *, note: str = "", show: bool = False) -> ManualScanPlot:
    """The plot of a manual scan, titled with the name of its entry and `note`."""
    _, label = settings.signal
    labels = ("1:2:1 over three heights", "at the middle height alone") if settings.height_step_um else None
    return ManualScanPlot(title=settings.entry_name + note, signal_label=label, unit=unit, show=show, labels=labels)


def fake_points(
    settings: ManualSettings,
    count: int = 300,
    *,
    start_ma: float = 20.0,
    stop_ma: float = 97.0,
    seed: int = 0,
) -> list[LockInPoint | VoltagePoint]:
    """Points shaped like a measured scan: the laser output with fringes, two dips and noise."""
    rng = np.random.default_rng(seed)
    current = np.linspace(start_ma, stop_ma, count) + rng.normal(0, 0.05, count)
    output = 600e-6 * (1 - np.exp(-(current - 17) / 50))
    fringes = 1 + 0.03 * np.sin(2 * np.pi * current / 1.6)
    dips = 1 - 0.35 * np.exp(-((current - 90.6) / 0.4) ** 2)
    dips -= 0.1 * np.exp(-((current - 77) / 0.5) ** 2)
    signal = output * fringes * dips + rng.normal(0, 2e-6, count)
    points: list[LockInPoint | VoltagePoint] = []
    for index, (current_ma, value) in enumerate(zip(current, signal)):
        shared = {
            "time_s": 2.0 * index,
            "current_ma": float(current_ma),
            "current_std_ma": 0.1,
            "monitor_v": float(current_ma) / settings.monitor_ma_per_v,
        }
        if settings.use_lockin:
            x, y = value * math.cos(math.radians(30)), value * math.sin(math.radians(30))
            point = LockInPoint(
                **shared, x=x, y=y, r=float(value), phase_deg=30.0, r_std=3e-6, reference_hz=600.0,
                overload=0,
            )
        else:
            point = VoltagePoint(
                **shared, voltage_v=float(value), voltage_std_v=1e-3, input_range_v=0.1, overload=0
            )
        points.append(point)
    return points


def plot_fake_data(
    settings: ManualSettings, count: int = 300, *, start_ma: float = 20.0, stop_ma: float = 97.0
) -> None:
    """Show the plot of a manual scan with fake points, to check its look without hardware."""
    plot = new_plot(settings, "V", note=" (fake data)")
    signal, _ = settings.signal
    for point in fake_points(settings, count, start_ma=start_ma, stop_ma=stop_ma):
        plot.points.append((point.current_ma, getattr(point, signal)))
    display(Image(plot.png(), width=shown_width(plot.figure)))


# --- reading the MFLI ----------------------------------------------------------------------------


def read_lockin(lockin: MFLI, average_s: float) -> tuple[Reading, np.ndarray]:
    """The lock-in signal and the Aux Input 1 voltages, over the same samples."""
    server, sample_path = lockin._session.daq_server, lockin._sample_path
    rate = lockin.settings.sample_rate_hz
    wanted = max(1, round(average_s * rate))
    chunks: list[dict[str, np.ndarray]] = []
    server.subscribe(sample_path)
    try:
        time.sleep(lockin.settings.settling_time_s)
        server.sync()  # drop samples from before this point
        deadline = time.monotonic() + average_s + 2
        while (missing := wanted - sum(len(chunk["x"]) for chunk in chunks)) > 0:
            if time.monotonic() > deadline:
                raise TimeoutError(f"the lock-in is {missing} of {wanted} samples short")
            data = server.poll(missing / rate, 100, 0, True)
            if sample_path in data:
                chunks.append(data[sample_path])
    finally:
        server.unsubscribe(sample_path)
    keys = ("x", "y", "frequency", "auxin0")
    x, y, frequency, monitor = (np.concatenate([chunk[key] for chunk in chunks]) for key in keys)
    return average_samples(x, y, frequency, overload=lockin._overloaded()), monitor


def set_up_voltage_input(lockin: MFLI, average_s: float) -> None:
    """DC-couple the voltage input and let the scope record it for `average_s`."""
    device, scope = lockin._device, lockin._device.scopes[0]
    # Rate: 60 MHz / 2^divider, the fastest at which one record lasts average_s
    divider = max(0, math.ceil(math.log2(average_s * SCOPE_RATE_HZ / SCOPE_LENGTH)))
    device.sigins[0].ac(0)
    device.demods[0].enable(1)  # its samples contain Aux Input 1
    scope.time(divider)
    scope.length(round(average_s * SCOPE_RATE_HZ / 2**divider))
    scope.trigenable(0)
    scope.channel(1)
    scope.channels[0].inputselect(0)  # voltage input
    scope.channels[0].bwlimit(0)  # average between samples instead of skipping
    lockin.settings = replace(lockin.settings, signal_input="voltage", ac_coupling=False)
    lockin._set_range(None)


def read_voltage(lockin: MFLI, average_s: float) -> tuple[np.ndarray, np.ndarray]:
    """The voltage input, recorded by the scope, and Aux Input 1 until the scope is done."""
    if lockin._overloaded():
        lockin._set_range(None)
    server, scope = lockin._session.daq_server, lockin._device.scopes[0]
    sample_path, wave_path = lockin._sample_path, f"/{lockin.device_id}/scopes/0/wave"
    waves: list[dict[str, Any]] = []
    monitor: list[np.ndarray] = []
    server.subscribe([sample_path, wave_path])
    try:
        server.sync()  # drop samples from before this point
        scope.single(1)
        scope.enable(1)
        deadline = time.monotonic() + average_s + 3
        while not (waves and monitor):
            if time.monotonic() > deadline:
                raise TimeoutError("no data from the scope or from Aux Input 1")
            data = server.poll(0.05, 100, 0, True)
            waves += data.get(wave_path, [])
            if sample_path in data:
                monitor.append(data[sample_path]["auxin0"])
    finally:
        scope.enable(0)
        server.unsubscribe([sample_path, wave_path])
    wave = waves[0]
    voltage = wave["wave"][:, 0] * wave["channelscaling"][0] + wave["channeloffset"][0]
    return voltage, np.concatenate(monitor)


def _append_row(path: Path, row: dict[str, Any]) -> None:
    """Add one row to a CSV file, with the header first if the file is new."""
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
