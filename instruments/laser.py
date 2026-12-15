"""Tunable laser interface. The real laser is not chosen yet.

To add it, write a class here with the methods of `TunableLaser` (inheriting is not
needed) and create it in the "Connect" cell of cavity_scan.ipynb.
"""

from typing import Any, Protocol

SPEED_OF_LIGHT_NM_THZ = 299_792.458


class TunableLaser(Protocol):
    frequency_range_thz: tuple[float, float]

    @property
    def frequency_thz(self) -> float:
        """Actual frequency: measured if the laser can, otherwise the setpoint."""
    def set_frequency(self, frequency_thz: float) -> None:
        """Tune and block until the output is stable."""
    def describe(self) -> dict[str, Any]:
        """Return the keys "model", "id" and "simulated" for the metadata."""
    def close(self) -> None: ...


def thz_to_nm(frequency_thz: float) -> float:
    """Vacuum wavelength."""
    return SPEED_OF_LIGHT_NM_THZ / frequency_thz


def nm_to_thz(wavelength_nm: float) -> float:
    return SPEED_OF_LIGHT_NM_THZ / wavelength_nm
