"""Cavity scan: step the laser, read the lock-in, save every point as it arrives (as a datman entry)."""

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol

import datman as dm
import numpy as np

from instruments.lockin import LockIn
from instruments.stage import Stage
from storage import TABLE, csv_rows, timestamp


class TunableLaser(Protocol):
    """What a laser driver must offer. The real laser is not chosen yet."""

    frequency_range_thz: tuple[float, float]

    @property
    def frequency_thz(self) -> float:
        """Actual frequency: measured if the laser can, otherwise the setpoint."""
    def set_frequency(self, frequency_thz: float) -> None:
        """Tune and block until the output is stable."""
    def describe(self) -> dict[str, Any]:
        """Return the keys "model", "id" and "simulated" for the metadata."""
    def close(self) -> None: ...


@dataclass(frozen=True)
class ScanSettings:
    start_thz: float
    stop_thz: float  # may be below start_thz for a downward scan
    step_ghz: float
    average_time_s: float = 0.2

    def __post_init__(self) -> None:
        if self.step_ghz <= 0 or self.average_time_s <= 0:
            raise ValueError("step_ghz and average_time_s must be positive")

    @property
    def frequencies_thz(self) -> np.ndarray:
        """Both ends included; the step is adjusted slightly if it does not fit."""
        steps = round(abs(self.stop_thz - self.start_thz) * 1e3 / self.step_ghz)
        return np.linspace(self.start_thz, self.stop_thz, steps + 1)


@dataclass(frozen=True)
class ScanPoint:
    time_s: float  # since the start of the scan
    setpoint_thz: float
    frequency_thz: float
    x: float
    y: float
    r: float
    phase_deg: float
    r_std: float
    reference_hz: float
    overload: int


@dataclass(frozen=True)
class ScanResult:
    entry: dm.Entry
    points: list[ScanPoint]
    status: str


def minimum_duration_s(settings: ScanSettings, lockin: LockIn) -> float:
    """Settling and averaging only, without the laser tuning time."""
    per_point = lockin.settings.settling_time_s + settings.average_time_s
    return len(settings.frequencies_thz) * per_point


def acquire(laser: TunableLaser, lockin: LockIn, settings: ScanSettings) -> Iterator[ScanPoint]:
    started = time.monotonic()
    for setpoint in settings.frequencies_thz:
        laser.set_frequency(float(setpoint))
        reading = lockin.read(settings.average_time_s, settle=True)
        yield ScanPoint(
            time_s=time.monotonic() - started,
            setpoint_thz=float(setpoint),
            frequency_thz=laser.frequency_thz,
            x=reading.x,
            y=reading.y,
            r=reading.r,
            phase_deg=reading.phase_deg,
            r_std=reading.r_std,
            reference_hz=reading.reference_hz,
            overload=int(reading.overload),
        )


def run_scan(
    laser: TunableLaser | None,
    lockin: LockIn,
    settings: ScanSettings,
    *,
    sample: str,
    name: str = "",
    tags: str | Iterable[str] = (),
    notes: str = "",
    stage: Stage | None = None,
    on_point: Callable[[ScanPoint], None] = lambda point: None,
    preview: Any = None,
    store: dm.Store | None = None,
) -> ScanResult:
    """Run the scan and seal it as one datman entry. `preview` is a figure, or a function that
    gives one at the end, such as ScanPlot.png.

    Interrupting the kernel seals the points taken so far. An instrument error keeps them as a
    draft instead (`datman drafts`). Simulated scans are tagged "simulated" and hidden.
    """
    if laser is None:
        raise ValueError("No laser connected: it needs a driver with the methods of TunableLaser")
    low, high = laser.frequency_range_thz
    if not all(low <= f <= high for f in (settings.start_thz, settings.stop_thz)):
        raise ValueError(f"The scan exceeds the laser range of {low}-{high} THz")

    devices = {"laser": laser, "lockin": lockin} | ({"stage": stage} if stage else {})
    instruments = {key: device.describe() for key, device in devices.items()}
    simulated = any(info["simulated"] for info in instruments.values())
    metadata: dict[str, Any] = {
        "sample": sample,
        "status": "running",
        "simulated": simulated,
        "started": timestamp(),
        "scan": asdict(settings),
        "lockin": asdict(lockin.settings),
        "signal_unit": f"{lockin.settings.unit} rms",
        "stage_position_um": stage.position._asdict() if stage else None,
        "instruments": instruments,
    }
    points: list[ScanPoint] = []
    status = "failed"
    with (store or dm.store()).new(
        name or f"{sample} laser scan {settings.start_thz:.4f}-{settings.stop_thz:.4f} THz",
        meta=metadata,
        tags=["laser-scan", *([tags] if isinstance(tags, str) else tags)] + ["simulated"] * simulated,
        notes=notes,
        priority=-1 if simulated else 0,
    ) as draft:
        with csv_rows(draft.path(TABLE), [field.name for field in fields(ScanPoint)]) as write:
            try:
                for point in acquire(laser, lockin, settings):
                    write(asdict(point))
                    points.append(point)
                    on_point(point)
                status = "completed"
            except KeyboardInterrupt:
                status = "interrupted"
        overloads = sum(point.overload for point in points)
        draft.meta |= {
            "status": status,
            "finished": timestamp(),
            "points": len(points),
            "overloaded_points": overloads,
        }
        if preview is not None:
            draft.preview(preview() if callable(preview) else preview)
    entry = draft.seal()  # sealed when the block ended: this only returns the entry
    print(f"Scan {status}: {len(points)} points saved as {entry.id} in {entry.folder.as_posix()}")
    if overloads:
        print(f"Warning: input overload at {overloads} points. Increase input_range.")
    return ScanResult(entry, points, status)
