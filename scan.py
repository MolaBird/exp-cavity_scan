"""Cavity scan: step the laser, read the lock-in, save every point as it arrives."""

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from instruments.laser import TunableLaser
from instruments.lockin import LockIn
from instruments.stage import Stage
from storage import csv_rows, new_scan_path, save_metadata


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
    path: Path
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
    directory: str | Path,
    sample: str,
    notes: str = "",
    stage: Stage | None = None,
    on_point: Callable[[ScanPoint], None] = lambda point: None,
) -> ScanResult:
    """Run the scan and save it. Interrupting the kernel keeps the points taken so far."""
    if laser is None:
        raise ValueError("No laser connected: add a driver in instruments/laser.py")
    low, high = laser.frequency_range_thz
    if not all(low <= f <= high for f in (settings.start_thz, settings.stop_thz)):
        raise ValueError(f"The scan exceeds the laser range of {low}-{high} THz")

    path = new_scan_path(directory, sample, settings.start_thz, settings.stop_thz)
    devices = {"laser": laser, "lockin": lockin} | ({"stage": stage} if stage else {})
    instruments = {name: device.describe() for name, device in devices.items()}
    metadata: dict[str, Any] = {
        "sample": sample,
        "notes": notes,
        "status": "running",
        "simulated": any(info["simulated"] for info in instruments.values()),
        "started": _timestamp(),
        "scan": asdict(settings),
        "lockin": asdict(lockin.settings),
        "signal_unit": f"{lockin.settings.unit} rms",
        "stage_position_um": stage.position._asdict() if stage else None,
        "instruments": instruments,
    }
    points: list[ScanPoint] = []
    status = "failed"
    with csv_rows(path, [field.name for field in fields(ScanPoint)]) as write:
        save_metadata(path, metadata)
        try:
            for point in acquire(laser, lockin, settings):
                write(asdict(point))
                points.append(point)
                on_point(point)
            status = "completed"
        except KeyboardInterrupt:
            status = "interrupted"
        finally:
            overloads = sum(point.overload for point in points)
            save_metadata(
                path,
                metadata
                | {
                    "status": status,
                    "finished": _timestamp(),
                    "points": len(points),
                    "overloaded_points": overloads,
                },
            )
    print(f"Scan {status}: {len(points)} points saved to {path}")
    if overloads:
        print(f"Warning: input overload at {overloads} points. Increase input_range.")
    return ScanResult(path, points, status)


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
