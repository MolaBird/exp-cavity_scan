# What is the wiggle in the manual QCL scans?

Data: the four manual scans of 2026-12-15, taken by stepping the laser current with the knob. They
are datman entries (tag `cavity-search`), found by the time stamp of the file they were imported
from. The waveguide scan is read from its `scan_corrected.csv`, with the wavelengths corrected.

| Scan | Entry | Original file | Sample |
|---|---|---|---|
| Waveguide | `20261215-173528-0me3` | `173528` | S0.97-DX-M0 (no mirror holes), used as the laser power reference |
| S1-D1-M8 | `20261215-184047-06t8` | `184047` | device 1 |
| S1-D2-M8 forward | `20261215-191032-0e0w` | `191032` | device 2 |
| S1-D2-M8 backward | `20261215-193454-0cc1` | `193454` | device 2, after optimizing the alignment, scanned downwards |

The samples are from the daily log of 2026-12-15.

## Findings

1. **The wiggle is an interference fringe** between two reflections about 30 mm of optical path
   apart (28-33 mm). It multiplies the signal, so it grows with laser power.
2. **It can be removed.** The typical error on points the fit never saw drops from 7-24 % to 3-9 %.
   Artificial resonances planted in the data keep 96-101 % of their depth.
3. **Some dips are water vapour** in the room air. They also show that the real wavelength range is
   2916.9-2923.5 nm (vacuum), not 2918-2925 nm.
4. **No cavity resonance is established yet.** The broad bumps in S1-D1-M8 are mostly a 2.4 nm
   ripple, as expected from reflections inside a silicon chip about 510 µm thick. The best
   candidate is a bump near 2919.1 nm, about 1 nm wide, in both S1-D2-M8 scans.

## Why a fringe

![Identification](figures/1_identification.png)

- In knob steps, the period shrinks steadily from about 4.5 to 2.4 as the current rises (top left).
  In optical frequency it is nearly constant, about 0.16 cm⁻¹ or 0.14 nm (top right). An
  interferometer does that; noise, drift or uneven knob steps do not.
- The frequency axis used for that test comes from the water lines, not from the fringes.
- The points are not hiding a much finer fringe. Every such reading makes the spacing vary by
  8-19 % along a scan, instead of 2-4 %.
- Its strength is a fixed share of the signal within a scan, but differs between scans: ±6 %
  (waveguide), ±14 % (D1), ±19-21 % (D2). Ripple in the laser power alone would be equal in all of
  them, so the sample or its alignment is probably part of the interferometer.
- The number of fringes differs between scans (44 to 51). A slow drift of the gap by about 5 µm
  during a scan would be enough to cause this, but it has not been tested.

**Why water vapour.** One amount of water reproduces the positions and relative depths of the dips
in the waveguide scan, and the same wavelength axis fits all four scans. The amount, about
3 x 10¹⁹ molecules/cm², is what 1.3 m of air with 1 % water contains. Other assignments of the dips
fit clearly worse. The axis is least certain at the low-current end, where only one weak line helps.

**What is 30 mm apart?** The scans give the optical path (length x index), not the place.
Candidates: an air gap of about 30 mm, such as lens to chip, or about 9 mm of silicon, such as the
length of the chip. It cannot be the 50 µm cavity (fringes about 20 nm apart) or the chip thickness
(about 2.4 nm).

## Removal

![Removal](figures/2_removal.png)

Each scan is fitted as *smooth signal x fringe x water vapour*, and the last two are divided out.
The fringe is one sine with a smoothly varying rate, so this is not a low-pass filter and sharp
features survive. The leftover scatter is 3-6 %, well above the detector noise (about 0.5 %). Its
cause is not known; small errors in each knob setting are one possibility.

## Devices compared with the waveguide

![Devices](figures/3_devices.png)

- **S1-D1-M8:** a ripple of 2.42 nm, ±10 %, explains 82 % of the variation beyond a smooth slope.
  The fall from 0.9 to 0.4 across the range is not explained by this.
- **S1-D2-M8:** both scans show a bump near 2919.1 nm, about 1 nm wide, 17 % high (forward) and 29 %
  high (backward). Their broad shapes correlate at 0.6, and neither matches S1-D1-M8 (0.1 or less).
  Two unrelated smooth curves would match this well in about 6-13 % of cases, so this is a lead, not
  a result. Above 2921 nm the two scans disagree.
- **Narrow features:** after removal, the point-to-point structure of the two D2 scans correlates
  only weakly (0.2-0.3), and no single narrow dip stands out in both.
- **Limits:** one step is about 0.046 nm. A resonance narrower than that (Q above about 60 000) can
  fall between two points. Dips shallower than about 10 % are lost in the scatter.

## Next measurements

1. **Locate the fringe:** hold the current fixed and move the z piezo by a few µm. If the signal
   oscillates with a period of 1.46 µm (half a wavelength), the gap that z changes is the
   interferometer. Averaging over one period then removes the fringe at the source.
2. **Or** measure the chip length and the lens-to-chip distance, and compare them with 9 and 30 mm.
3. **Suppress it:** tilt the chip or the optics slightly, or use anti-reflection coated optics.
4. **Use finer steps,** about 0.015 nm. At high current there are only 2.4 points per fringe now.
5. **Repeat each device scan** without touching the alignment, to see which features are real.

## Reproduce

```
python analysis/scripts/run_analysis.py       # figures/ and results/ (about 1 min)
python analysis/scripts/validate_removal.py   # checks of the removal (a few min)
```

`results/*.csv` holds the raw and cleaned signal of every point with the calibrated wavelength.
`reference/h2o_lines_hitran.csv` holds the water lines from [HITRAN](https://hitran.org).
