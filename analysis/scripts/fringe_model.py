"""Model of a manual scan: smooth signal x interference fringe x water-vapour absorption.

Positions are knob steps, counted from the lowest current. All scans use the same steps:
step = (recorded wavelength - 2918 nm) / 0.048 nm.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import datman as dm
import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from instruments.laser import thz_to_nm  # noqa: E402
from storage import TABLE, read_table  # noqa: E402

WATER_LINES = ROOT / "analysis" / "reference" / "h2o_lines_hitran.csv"
LAST_STEP = 145
BASELINE_KNOTS = 14
PHASE_ORDER = 4  # polynomial part of the fringe phase
WANDER_KNOTS = 10  # slow deviation from that polynomial, held to about 0.3 rad
WANDER_RAD = 0.3
MODEL_ERROR = 0.02  # relative; keeps the few smallest errors from dominating


@dataclass(frozen=True)
class Scan:
    label: str
    step: np.ndarray
    signal: np.ndarray  # V rms
    noise: np.ndarray  # relative

    def keep(self, mask: np.ndarray) -> "Scan":
        return Scan(self.label, self.step[mask], self.signal[mask], self.noise[mask])


@dataclass(frozen=True)
class Fit:
    """Every component is a logarithm at the scan's steps, so components add up."""

    scan: Scan
    baseline: np.ndarray
    fringe: np.ndarray
    water: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray  # rad
    water_column: float  # molecules/cm2
    predict_fringe: Callable[[np.ndarray], np.ndarray]

    @property
    def cleaned(self) -> np.ndarray:
        return self.scan.signal * np.exp(-self.fringe - self.water)

    @property
    def residual(self) -> np.ndarray:
        return np.log(self.cleaned) - self.baseline

    @property
    def fringe_rate(self) -> np.ndarray:
        """Fringes per knob step, from a smooth fit to the phase."""
        curve = np.polynomial.Polynomial.fit(self.scan.step, self.phase / (2 * np.pi), 4)
        return curve.deriv()(self.scan.step)


def legacy_entry(stamp: str) -> dm.Entry:
    """The datman entry of a run saved before datman, by the time stamp of its old file name."""
    (entry,) = dm.find(where={"imported_from": lambda path: stamp in path}, hidden=True)
    return entry


def read_scan(label: str, stamp: str) -> Scan:
    """A manual scan of 2026-12-15, with corrected wavelengths where the entry has them."""
    entry = legacy_entry(stamp)
    data = read_table(entry, "scan_corrected.csv" if "scan_corrected.csv" in entry.files else TABLE)
    step = (thz_to_nm(data["frequency_thz"]) - 2918) / 0.048
    data, step = data[np.argsort(step)], np.sort(step)
    # 0.35 uV detector noise, plus 0.4 % relative
    return Scan(label, step, data["r"], np.hypot(0.004, 0.35e-6 / data["r"]))


# --- Water vapour and laser tuning ---------------------------------------------------


def water_cross_section(wavenumber: np.ndarray) -> np.ndarray:
    """Absorption cross-section in cm2 per molecule, for Lorentzian lines at 1 atm."""
    center, strength, width = np.loadtxt(WATER_LINES, delimiter=",", skiprows=1).T
    detuning = np.asarray(wavenumber)[:, None] - center
    return (strength * width / np.pi / (detuning**2 + width**2)).sum(axis=1)


def tuning_curve(parameters: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Laser wavenumber (cm-1): quadratic, because heating grows faster than current."""
    u = _unit(step)
    return parameters[0] - parameters[1] * u - parameters[2] * u**2


def fit_tuning(scans: list[Scan], fringes: list[np.ndarray], start: np.ndarray) -> np.ndarray:
    """Find the shared tuning curve that best lines up the water lines in all scans.

    Returns the three curve parameters, then the step offset of every scan but the first.
    """

    def misfit(p: np.ndarray) -> float:
        total = 0.0
        for scan, fringe, shift in zip(scans, fringes, np.r_[0, p[3:]]):
            water = water_cross_section(tuning_curve(p, scan.step + shift))
            columns = np.column_stack([_splines(scan.step, 9), fringe, -1e19 * water])
            _, residual = _linear_fit(columns, np.log(scan.signal), _weights(scan))
            total += float((residual**2 * _weights(scan) ** 2).sum())
        return total

    start = np.r_[start, np.zeros(len(scans) - 1)]
    size = np.r_[0.05, 0.1, 0.1, np.full(len(scans) - 1, 0.7)]
    simplex = start + np.vstack([np.zeros(len(start)), np.diag(size)])
    options = {"initial_simplex": simplex, "maxiter": 3000, "xatol": 1e-3, "fatol": 0.05}
    return minimize(misfit, start, method="Nelder-Mead", options=options).x


# --- Fringe --------------------------------------------------------------------------


def fit_scan(scan: Scan, wavenumber: np.ndarray | None = None) -> Fit:
    """Fit baseline, fringe and, if the wavenumber of each step is known, water vapour."""
    log_signal, weights = np.log(scan.signal), _weights(scan)
    water = np.zeros(len(scan.step)) if wavenumber is None else water_cross_section(wavenumber)
    baseline = _splines(scan.step, BASELINE_KNOTS)
    u = _unit(scan.step)

    def columns(phase: np.ndarray) -> np.ndarray:
        parts = [baseline, np.cos(phase), u * np.cos(phase)]
        return np.column_stack(parts if wavenumber is None else [*parts, -1e19 * water])

    def residuals(p: np.ndarray) -> np.ndarray:
        _, residual = _linear_fit(columns(_phase(p, scan.step)), log_signal, weights)
        return np.r_[residual * weights, p[PHASE_ORDER + 1 :] / WANDER_RAD]

    def solve(start: np.ndarray) -> np.ndarray:
        return least_squares(residuals, start, x_scale=0.05, loss="soft_l1")

    starts = [
        np.r_[offset, _linear_rate(first, last), np.zeros(PHASE_ORDER - 2)]
        for first in np.arange(0.18, 0.32, 0.02)
        for last in np.arange(0.34, 0.46, 0.02)
        for offset in (0.0, np.pi / 2)
    ]
    best = min((solve(start) for start in starts), key=lambda solution: solution.cost).x
    best = solve(np.r_[best, np.zeros(WANDER_KNOTS + 2)]).x

    phase = _phase(best, scan.step)
    coefficients, _ = _linear_fit(columns(phase), log_signal, weights)
    size = baseline.shape[1]
    a0, a1 = coefficients[size : size + 2]
    column = 0.0 if wavenumber is None else max(0.0, coefficients[-1]) * 1e19

    def predict(step: np.ndarray) -> np.ndarray:
        return (a0 + a1 * _unit(step)) * np.cos(_phase(best, step))

    return Fit(
        scan=scan,
        baseline=baseline @ coefficients[:size],
        fringe=predict(scan.step),
        water=-column * water,
        amplitude=np.abs(a0 + a1 * u),
        phase=phase,
        water_column=column,
        predict_fringe=predict,
    )


def _phase(p: np.ndarray, step: np.ndarray) -> np.ndarray:
    phase = legendre.legval(_unit(step), p[: PHASE_ORDER + 1])
    wander = p[PHASE_ORDER + 1 :]
    return phase + _splines(step, WANDER_KNOTS) @ wander if wander.size else phase


def _linear_rate(first: float, last: float) -> np.ndarray:
    """Legendre terms of a phase whose rate runs from `first` to `last` fringes per step."""
    half = np.pi * LAST_STEP
    return np.array([half * (first + last) / 2, half * (last - first) / 6])


def _unit(step: np.ndarray) -> np.ndarray:
    return 2 * np.asarray(step) / LAST_STEP - 1


def _splines(step: np.ndarray, knots: int) -> np.ndarray:
    """Cubic B-splines on evenly spaced knots over the full scan range."""
    edges = np.linspace(0, LAST_STEP, knots)
    padded = np.r_[[edges[0]] * 3, edges, [edges[-1]] * 3]
    return BSpline.design_matrix(np.clip(step, 0, LAST_STEP - 1e-9), padded, 3).toarray()


def _weights(scan: Scan) -> np.ndarray:
    return 1 / np.hypot(scan.noise, MODEL_ERROR)


def _linear_fit(
    columns: np.ndarray, target: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coefficients = np.linalg.lstsq(columns * weights[:, None], target * weights, rcond=None)[0]
    return coefficients, target - columns @ coefficients
