"""Check that the fringe model predicts unseen points and leaves real resonances alone.

Run: python analysis/scripts/validate_removal.py (takes a few minutes)
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from fringe_model import Scan, fit_scan
from run_analysis import analyse

FOLDS = 8
DIP_DEPTH = 0.2
DIP_CENTERS = (45, 62, 80, 95, 112)  # knob steps


def held_out_scatter(scan: Scan, wavenumber: np.ndarray) -> tuple[float, float]:
    """Typical relative error on points left out of the fit, without and with the fringe."""
    fold = np.random.default_rng(1).permutation(len(scan.step)) % FOLDS
    without, with_fringe = [], []
    for index in range(FOLDS):
        used, left_out = fold != index, fold == index
        fit = fit_scan(scan.keep(used), wavenumber[used])
        smooth = np.interp(scan.step[left_out], scan.step[used], fit.baseline + fit.water)
        error = np.log(scan.signal[left_out]) - smooth
        without.extend(error)
        with_fringe.extend(error - fit.predict_fringe(scan.step[left_out]))
    return _robust_std(without), _robust_std(with_fringe)


def recovered_depth(scan: Scan, wavenumber: np.ndarray, width: float) -> np.ndarray:
    """Plant Lorentzian dips of `width` steps; return the share of each that survives."""
    original = np.log(fit_scan(scan, wavenumber).cleaned)
    shares = []
    for center in DIP_CENTERS:
        dip = np.log(1 - DIP_DEPTH / (1 + ((scan.step - center) / (width / 2)) ** 2))
        planted = replace(scan, signal=scan.signal * np.exp(dip))
        change = np.log(fit_scan(planted, wavenumber).cleaned) - original
        near = abs(scan.step - center) < 3 * width + 4
        shares.append(change[near] @ dip[near] / (dip[near] @ dip[near]))
    return np.array(shares)


def _robust_std(values: list[float]) -> float:
    return float(1.4826 * np.median(np.abs(values)))


def main() -> None:
    fits, wavenumbers = analyse()
    scans = [fit.scan for fit in fits]
    with ProcessPoolExecutor() as pool:
        scatter = pool.map(held_out_scatter, scans, wavenumbers)
        tests = [(i, width) for i in (1, 2) for width in (1.5, 3, 6, 12)]
        shares = pool.map(
            recovered_depth,
            [scans[i] for i, _ in tests],
            [wavenumbers[i] for i, _ in tests],
            [width for _, width in tests],
        )
        for scan, (before, after) in zip(scans, scatter):
            print(f"{scan.label:18} unseen points: {before * 100:.1f} % -> {after * 100:.1f} %")
        for (i, width), share in zip(tests, shares):
            print(f"{scans[i].label:18} planted dip, {width:4} steps wide: "
                  f"{share.min() * 100:.0f}-{share.max() * 100:.0f} % recovered")


if __name__ == "__main__":
    main()
