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
    fluctuation: float = 0.0  # relative change of the signal from one reading to the next
    # Stray beam from the objective (study 2026-12-24_fringes_modeling): it misses the chip and
    # interferes with the signal, which travels stray_path_mm further and gains one period of phase
    # for every fringe_period_um of chip z (stage x)
    stray_v: float = 0.0  # what the stray beam alone would read
    stray_path_mm: float = 62.54
    fringe_period_um: float = 1.57
    time_scale: float = 0.1  # waiting time relative to the real instruments
    position: Position = Position(10.0, 10.0, 10.0)
    frequency_thz: float = 195.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def signal(self) -> float:
        dx, dy, dz = (a - b for a, b in zip(self.position, self.optimum))
        # Stage x is the chip's growth direction (focus): the coupling changes slowly along it
        coupling = np.exp(
            -2 * (dy**2 + dz**2) / self.mode_radius_um**2 - 2 * dx**2 / self.depth_um**2
        )
        detuning = 2e3 * (self.frequency_thz - self.resonance_thz) / self.linewidth_ghz
        signal = self.peak_v * coupling * (self.background + 1 / (1 + detuning**2))
        if self.stray_v:
            cycles = (
                self.frequency_thz * self.stray_path_mm / 0.299792458  # THz mm / (mm/ps)
                + self.position.x / self.fringe_period_um
            )
            signal += self.stray_v + 2 * np.sqrt(signal * self.stray_v) * np.cos(2 * np.pi * cycles)
        return float(signal)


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
        signal = self._setup.signal() * (1 + self._setup.rng.normal(0, self._setup.fluctuation))
        phase = np.radians(30)
        return average_samples(
            signal * np.cos(phase) + noise[0],
            signal * np.sin(phase) + noise[1],
            np.full(count, 600.0),
            overload=False,
        )


def simulated_instruments(
    setup: VirtualSetup | None = None,
) -> tuple[SimulatedStage, SimulatedLockIn, SimulatedLaser]:
    setup = setup or VirtualSetup()
    return (
        SimulatedStage(setup),
        SimulatedLockIn(setup),
        SimulatedLaser(setup),
    )
