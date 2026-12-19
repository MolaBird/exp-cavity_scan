"""Simulated instruments sharing one virtual setup, for testing without hardware."""

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from instruments.lockin import LockInSettings, Reading, average_samples
from instruments.stage import Position, check_travel


@dataclass
class VirtualSetup:
    """Truth behind the simulation: one cavity resonance and one optimal position."""

    optimum: Position = Position(12.1, 8.7, 11.5)
    mode_radius_um: float = 3.0
    depth_um: float = 10.0
    resonance_thz: float = 195.0
    linewidth_ghz: float = 5.0
    peak_v: float = 1e-3
    background: float = 0.1  # off-resonance transmission relative to the peak
    noise_v: float = 5e-6
    time_scale: float = 0.1  # waiting time relative to the real instruments
    position: Position = Position(10.0, 10.0, 10.0)
    frequency_thz: float = 195.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def signal(self) -> float:
        dx, dy, dz = (a - b for a, b in zip(self.position, self.optimum))
        coupling = np.exp(
            -2 * (dx**2 + dy**2) / self.mode_radius_um**2 - 2 * dz**2 / self.depth_um**2
        )
        detuning = 2e3 * (self.frequency_thz - self.resonance_thz) / self.linewidth_ghz
        return float(self.peak_v * coupling * (self.background + 1 / (1 + detuning**2)))


class _SimulatedDevice:
    def __init__(self, setup: VirtualSetup) -> None:
        self._setup = setup

    def describe(self) -> dict[str, Any]:
        return {"model": type(self).__name__, "id": None, "simulated": True}

    def close(self) -> None:
        pass


class SimulatedStage(_SimulatedDevice):
    travel = Position(20.0, 20.0, 20.0)

    @property
    def position(self) -> Position:
        return self._setup.position

    def move_to(self, target: Position) -> None:
        check_travel(target, self.travel)
        self._setup.position = Position(*(float(value) for value in target))

    def close(self) -> None:
        self._setup.position = Position(0.0, 0.0, 0.0)  # the real stage zeroes its voltages


class SimulatedLaser(_SimulatedDevice):
    frequency_range_thz = (190.0, 200.0)

    @property
    def frequency_thz(self) -> float:
        return self._setup.frequency_thz

    def set_frequency(self, frequency_thz: float) -> None:
        self._setup.frequency_thz = float(frequency_thz)


class SimulatedLockIn(_SimulatedDevice):
    def __init__(self, setup: VirtualSetup) -> None:
        super().__init__(setup)
        self.settings = LockInSettings()

    def configure(self, settings: LockInSettings) -> None:
        self.settings = settings

    def read(self, average_time_s: float, *, settle: bool = False) -> Reading:
        wait = average_time_s + (self.settings.settling_time_s if settle else 0)
        time.sleep(wait * self._setup.time_scale)
        count = max(1, round(average_time_s * self.settings.sample_rate_hz))
        noise = self._setup.rng.normal(0, self._setup.noise_v, (2, count))
        phase = np.radians(30)
        return average_samples(
            self._setup.signal() * np.cos(phase) + noise[0],
            self._setup.signal() * np.sin(phase) + noise[1],
            np.full(count, 600.0),
            overload=False,
        )


class SimulatedCamera(_SimulatedDevice):
    """Two 8 um couplers 50 um apart, with the input spot near the left one."""

    def snapshot(self) -> np.ndarray:
        row, col = np.mgrid[0:270, 0:360] / 4.0  # 4 px per um
        image = self._setup.rng.normal(60, 5, row.shape)
        for left in (16, 66):
            image[(abs(col - left - 4) < 4) & (abs(row - 34) < 4)] += 120
        dx, dy = (self._setup.position[i] - self._setup.optimum[i] for i in (0, 1))
        image += 700 * np.exp(-((col - 20 - dx) ** 2 + (row - 34 - dy) ** 2) / 4)
        return np.clip(image, 0, 1023).astype(np.uint16)


def simulated_instruments(
    setup: VirtualSetup | None = None,
) -> tuple[SimulatedStage, SimulatedLockIn, SimulatedLaser, SimulatedCamera]:
    setup = setup or VirtualSetup()
    return (
        SimulatedStage(setup),
        SimulatedLockIn(setup),
        SimulatedLaser(setup),
        SimulatedCamera(setup),
    )
