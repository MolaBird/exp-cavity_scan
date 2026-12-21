"""Identify the fringe, remove it, and compare the devices with the waveguide.

Run from anywhere: python analysis/scripts/run_analysis.py
Writes analysis/figures/*.png and analysis/results/*.csv.
"""


import matplotlib
import numpy as np
from fringe_model import (
    ROOT,
    Fit,
    fit_scan,
    fit_tuning,
    read_scan,
    tuning_curve,
    water_cross_section,
)
from matplotlib.figure import Figure

FIGURES, RESULTS = ROOT / "analysis" / "figures", ROOT / "analysis" / "results"
SCANS = {  # time stamps of the original files, which the datman entries record as imported_from
    "Waveguide": "20261215_173528",
    "S1-D1-M8": "20261215_184047",
    "S1-D2-M8 forward": "20261215_191032",
    "S1-D2-M8 backward": "20261215_193454",
}
# Start of the tuning fit: found once by a grid search over offset, range and curvature
TUNING_START = np.array([3424.9, 3.9, 0.45])

COLORS = dict(zip(SCANS, ("#666666", "#257de0", "#f47230", "#00b894")))
INK, GRID = "#191919", "#e6e6e6"
STYLE = {
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
}


def analyse() -> tuple[list[Fit], list[np.ndarray]]:
    """Fit every scan and return the fits with the laser wavenumber at each step."""
    scans = [read_scan(label, stamp) for label, stamp in SCANS.items()]
    tuning = fit_tuning(scans, [fit_scan(scan).fringe for scan in scans], TUNING_START)
    shifts = np.r_[0, tuning[3:]]
    wavenumbers = [tuning_curve(tuning, s.step + shift) for s, shift in zip(scans, shifts)]
    print("Step offsets relative to the waveguide scan:", np.round(shifts, 2))
    return [fit_scan(s, nu) for s, nu in zip(scans, wavenumbers)], wavenumbers


def transmission(
    fit: Fit, wavenumber: np.ndarray, reference: Fit, reference_nu: np.ndarray
) -> np.ndarray:
    """Cleaned signal over the smooth waveguide signal; NaN outside the waveguide's range."""
    order = np.argsort(reference_nu)
    laser = np.interp(
        wavenumber, reference_nu[order], reference.baseline[order], left=np.nan, right=np.nan
    )
    return fit.cleaned / np.exp(laser)


def fit_ripple(wavelength: np.ndarray, ratio: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Fit a slope plus one slow sine to log(ratio), ignoring the weakest 8 points.

    Returns the period (nm), the relative amplitude, the share of the variance that the
    sine explains beyond the slope, and the fitted ratio at every point.
    """
    used = np.isfinite(ratio) & (np.arange(len(ratio)) >= 8)
    target, u = np.log(ratio[used]), wavelength - wavelength.mean()
    trend = np.vander(u, 3)

    def solve(columns: np.ndarray) -> tuple[float, np.ndarray]:
        coefficients = np.linalg.lstsq(columns[used], target, rcond=None)[0]
        return float(((target - columns[used] @ coefficients) ** 2).sum()), coefficients

    def with_sine(period: float) -> np.ndarray:
        angle = 2 * np.pi * u / period
        return np.column_stack([trend, np.cos(angle), np.sin(angle)])

    period = min(np.arange(1.0, 5.0, 0.02), key=lambda trial: solve(with_sine(trial))[0])
    error, coefficients = solve(with_sine(period))
    explained = 1 - error / solve(trend)[0]
    return period, np.hypot(*coefficients[-2:]), explained, np.exp(with_sine(period) @ coefficients)


def shape_correlation(
    first: Fit, first_nu: np.ndarray, second: Fit, second_nu: np.ndarray, reference: np.ndarray
) -> float:
    """Correlation of two smooth signals over 2917.3-2923.4 nm, after removing a parabola.

    `reference` is the log signal to divide by, on the same 200-point wavelength grid.
    """
    grid = np.linspace(2917.3, 2923.4, 200)

    def shape(fit: Fit, nu: np.ndarray) -> np.ndarray:
        smooth = np.interp(grid, 1e7 / nu, fit.baseline) - reference
        return smooth - np.polynomial.Polynomial.fit(grid, smooth, 2)(grid)

    return float(np.corrcoef(shape(first, first_nu), shape(second, second_nu))[0, 1])


def fringe_spacing(fit: Fit, wavenumber: np.ndarray) -> np.ndarray:
    return -np.gradient(wavenumber, fit.scan.step) / fit.fringe_rate


def plot_identification(fits: list[Fit], wavenumbers: list[np.ndarray]) -> Figure:
    figure = Figure(figsize=(11, 8), layout="constrained")
    grid = figure.add_gridspec(2, 2)
    rate, spacing, water = (figure.add_subplot(g) for g in (grid[0, 0], grid[0, 1], grid[1, :]))
    for fit, nu in zip(fits, wavenumbers):
        color, label = COLORS[fit.scan.label], fit.scan.label
        rate.plot(fit.scan.step, 1 / fit.fringe_rate, color=color, label=label)
        spacing.plot(fit.scan.step, fringe_spacing(fit, nu), color=color, label=label)
    rate.set(title="Fringe period in knob steps: shrinks with current", xlabel="Knob step",
             ylabel="Steps per fringe", ylim=(0, 6))
    spacing.set(title="Fringe period in optical frequency: nearly constant", xlabel="Knob step",
                ylabel="Fringe spacing (cm$^{-1}$)", ylim=(0, 0.3))
    rate.legend(frameon=False)

    fit, nu = fits[0], wavenumbers[0]
    axis = np.linspace(nu.min() - 0.1, nu.max() + 0.1, 3000)
    water.plot(1e7 / nu, np.exp(fit.residual + fit.water), ".-", color=COLORS["Waveguide"], lw=1,
               label="Waveguide scan, smooth signal and fringe removed")
    water.plot(1e7 / axis, np.exp(-fit.water_column * water_cross_section(axis)), color="#257de0",
               label="Water vapour (HITRAN), one fitted amount")
    water.set(title="The remaining dips are water vapour, which calibrates the wavelength",
              xlabel="Calibrated vacuum wavelength (nm)", ylabel="Relative signal")
    water.legend(frameon=False, loc="lower left")
    return figure


def plot_removal(fits: list[Fit], wavenumbers: list[np.ndarray]) -> Figure:
    figure = Figure(figsize=(11, 11), layout="constrained")
    for axes, fit, nu in zip(figure.subplots(4, 1, sharex=True), fits, wavenumbers):
        color = COLORS[fit.scan.label]
        axes.plot(1e7 / nu, fit.scan.signal * 1e6, ".-", color=color, alpha=0.35, lw=1, label="Raw")
        axes.plot(1e7 / nu, fit.cleaned * 1e6, ".-", color=color, label="Fringe and water removed")
        axes.set(title=fit.scan.label, ylabel="R (µV rms)", ylim=(0, None))
        axes.legend(frameon=False, loc="upper left")
    axes.set_xlabel("Calibrated vacuum wavelength (nm)")
    return figure


def plot_devices(fits: list[Fit], wavenumbers: list[np.ndarray]) -> Figure:
    figure = Figure(figsize=(11, 8), layout="constrained")
    for axes, members in zip(figure.subplots(2, 1, sharex=True), ((1,), (2, 3))):
        for i in members:
            ratio = transmission(fits[i], wavenumbers[i], fits[0], wavenumbers[0])
            smooth = ratio * np.exp(-fits[i].residual)
            wavelength, label = 1e7 / wavenumbers[i], fits[i].scan.label
            axes.plot(wavelength, ratio, ".", color=COLORS[label], alpha=0.5)
            axes.plot(wavelength, smooth, color=COLORS[label], lw=2, label=label)
            if i == 1:
                period, amplitude, _, ripple = fit_ripple(wavelength, ratio)
                text = f"Slope + {period:.2f} nm ripple (±{amplitude * 100:.0f} %)"
                axes.plot(wavelength, ripple, "--", color=INK, lw=1.2, label=text)
        axes.set(ylabel="Signal / waveguide signal", ylim=(0, None))
        axes.legend(frameon=False, loc="lower left")
    figure.axes[0].set_title("Device signal relative to the waveguide (dots: points, line: smooth fit)")
    axes.set_xlabel("Calibrated vacuum wavelength (nm)")
    return figure


def save_table(fit: Fit, wavenumber: np.ndarray, ratio: np.ndarray) -> None:
    columns = {
        "step": fit.scan.step,
        "recorded_nm": 2918 + 0.048 * fit.scan.step,
        "calibrated_nm": 1e7 / wavenumber,
        "wavenumber_cm": wavenumber,
        "raw_v": fit.scan.signal,
        "cleaned_v": fit.cleaned,
        "fringe_factor": np.exp(fit.fringe),
        "water_factor": np.exp(fit.water),
        "relative_to_waveguide": ratio,
    }
    name = fit.scan.label.replace(" ", "_") + ".csv"
    np.savetxt(RESULTS / name, np.column_stack(list(columns.values())), fmt="%.7g",
               delimiter=",", header=",".join(columns), comments="")


def summarise(fit: Fit, nu: np.ndarray) -> str:
    spacing = fringe_spacing(fit, nu)[6:-6]
    return (
        f"{fit.scan.label:18} fringe +/-{fit.amplitude.mean() * 100:4.1f} %, "
        f"spacing {spacing.mean():.3f} +/- {spacing.std():.3f} cm-1, "
        f"optical path {0.5 * 10 / spacing.mean():.0f} mm, "
        f"leftover scatter {np.std(fit.residual[fit.scan.step > 30]) * 100:.1f} %, "
        f"water {fit.water_column:.1e} /cm2"
    )


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    fits, wavenumbers = analyse()
    print(f"Calibrated range: {1e7 / wavenumbers[0][0]:.2f} to {1e7 / wavenumbers[0][-1]:.2f} nm")
    for fit, nu in zip(fits, wavenumbers):
        print(summarise(fit, nu))
        ratio = transmission(fit, nu, fits[0], wavenumbers[0])
        save_table(fit, nu, ratio)
        if fit is not fits[0]:
            period, amplitude, explained, _ = fit_ripple(1e7 / nu, ratio)
            print(f"{'':18} slow ripple: {period:.2f} nm, +/-{amplitude * 100:.0f} %, "
                  f"explains {explained * 100:.0f} % of the variation beyond a smooth slope")
    grid = np.linspace(2917.3, 2923.4, 200)
    waveguide = np.interp(grid, 1e7 / wavenumbers[0], fits[0].baseline)
    print("Correlation of broad shapes (divided by the waveguide / not divided):")
    for i, j in ((2, 3), (1, 2), (1, 3)):
        pair = fits[i], wavenumbers[i], fits[j], wavenumbers[j]
        divided, plain = (shape_correlation(*pair, ref) for ref in (waveguide, 0 * waveguide))
        print(f"  {fits[i].scan.label} and {fits[j].scan.label}: {divided:.2f} / {plain:.2f}")
    plots = {"1_identification": plot_identification, "2_removal": plot_removal, "3_devices": plot_devices}
    with matplotlib.rc_context(STYLE):
        for name, plot in plots.items():
            plot(fits, wavenumbers).savefig(FIGURES / f"{name}.png", dpi=130)


if __name__ == "__main__":
    main()
