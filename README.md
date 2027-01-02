# Photonic crystal cavity scan

Aligns a photonic crystal cavity with a piezo stage, then records its spectrum with a tunable
laser and a lock-in amplifier. Open `manual_scan.ipynb` and run it from top to bottom, or
`manual_scan_dither.ipynb` for a scan without the fringes of the stray beam. Set
`SIMULATE = True` in the Connect cell to try it without the hardware.

New methods are tried in a module and a dated notebook of their own, which use the core modules
without changing them. They move into the core once they are proven.

## Setup

1. `pip install -r requirements.txt`, then `datman setup` once on this computer (the data folders on
   this computer and on the network drive). `datman.toml` fixes the project name.
2. Stage: install Thorlabs Kinesis (64-bit), and close its GUI before connecting. Closing the stage in the notebook ramps its voltages to zero and zeroes the position sensors, which takes about 25 s: 0 µm is then at 0 V, the centre of 10 µm at about 40 V, and the whole 0–20 µm within the 75 V of the piezos. The controller forgets the zero when it is switched off, so connecting zeroes as well in that case.
3. Lock-in: install LabOne and keep its data server running.
4. Camera: use ThorCam on its own to look at the chip. Only the alignment to a reference image
   (`image_alignment.py`) opens the camera, and ThorCam must not hold it meanwhile. It needs the
   Python SDK that comes with ThorCam: in
   `C:\Program Files\Thorlabs\Scientific Imaging\Scientific Camera Support\Scientific_Camera_Interfaces.zip`,
   extract `SDK\Python Toolkit\thorlabs_tsi_camera_python_sdk_package.zip` and `pip install` that file.

## Files

| File | Purpose |
|---|---|
| `manual_scan.ipynb` | The standard workflow: connect, align, manual scan |
| `manual_scan_dither.ipynb` | The same with chip z shaken by ±0.57 µm at 18 Hz (`dither.py`), which averages away the fringes of the stray beam; also the continuous scan (`continuous_scan.py`) and, for a device that gives no signal, the alignment to a reference image (`image_alignment.py`) |
| `instruments/stage.py` | BPC303 + MAX311D |
| `instruments/lockin.py` | MFLI |
| `instruments/simulated.py` | Simulated version of every instrument |
| `alignment.py` | Signal optimization: walks the chip axes y, x, z in turn, as by hand |
| `live_signal.py` | Live signal with its distribution; keeps the trace if asked |
| `scan.py` | Cavity scan with a tunable laser, which still needs a driver |
| `manual_scan.py` | Manual scan, with the laser current set by hand, until the laser has a driver |
| `storage.py` | Reading the data of an entry, writing rows as they arrive, attaching files |
| `plotting.py` | Plots and their look: fonts, ticks, colors. Live plots draw in a thread of their own |
| `scripts/` | One-off jobs, such as the import of the data taken before datman |
| `tests/` | Hardware-free tests: `python -m unittest` |

In test:

| File | Purpose |
|---|---|
| `2026-12-27_fringes.ipynb` | Fringes with and without polarizer, read at three heights, and with the dither |
| `2027-01-01_image_alignment.ipynb` | Alignment to a reference image on its own, and its check against the signal on a device that gives one. For a scan, its cells are in `manual_scan_dither.ipynb` |
| `fringes.py` | Contrast of the fringes in manual scans; the manual scan at three heights, whose entries keep R of each height in `r_minus`, `r_center`, `r_plus` and the 1:2:1 average in `x`, `y`, `r` |
| `dither.py` | Chip z shaken by ±0.57 µm at 18 Hz by the piezo controller's own waveform in closed loop, so that the fringes average away: the manual scan with it, shaken from its first point until Finish (the dither is in `scan.dither` of the entry), a check of the sine, and the scan along chip z that shows the fringes plain and shaken (`z_scan.csv`). The controller reports only 15% of a motion at 18 Hz, and its voltage only up to 75 V |
| `continuous_scan.py` | The dithered manual scan without clicks: a point every `average_time_s`, back to back, while the laser current is turned by hand. The stop button of the cell pauses it, running the cell again goes on, and Finish seals the run (`scan.continuous` of the entry counts the points read this way). Refuses a lock-in filter that delays the signal by more than a quarter of a point |
| `image_alignment.py` | Alignment of a device that gives no signal, such as a high-Q cavity off resonance, by the camera image with the LED off. The reference is the image of an aligned waveguide device: kept by `take_reference`, or a screenshot of the ThorCam view. `align_to_image` compares the fine pattern inside each spot of light with the reference's, sets the focus by the size of the spots, scans x and y across the window, and refines in finer steps. A match below 0.8 counts as not found: the stage then goes back to where it started. Tested on the setup on 1 Jan 2027 against the screenshot `alignment-ref.png`, without a signal to check against |
| `instruments/camera.py` | CS165MU, opened only for those two calls |

## Data

Data is kept with [datman](https://github.com/MolaBird/tool-datman), outside this repository: each
run is one sealed entry in the local data folder, copied at once to the network drive. An entry
holds `data/scan.csv` (one row per point, with X, Y and R in V or A rms), the settings and results
as metadata, the notes, and the final plot as its preview. datman also records the commit and the
notebook that made it.

- **Laser scan** (`run_scan`): tagged `laser-scan`. Its name is set by `NAME`, or made from the
  sample and the range.
- **Manual scan** (`ManualScan`): tagged `manual-scan`. Its name is set by `name` in
  `ManualSettings`, or made from the sample, and is also the title of its plot. "Finish" seals it;
  rerunning the cell continues an unfinished run.
- **Live signal** (`signal_trace.save(...)`): tagged `live-signal`, only when saved. Its metadata
  holds the mean and std of the range chosen.
- **Extra files** (`attach`, `manual.attach`): files or a screenshot from the clipboard. An
  unfinished run takes them in, below `extra/`; a sealed one gets an entry of its own, tagged
  `extra-files`, that names it in `meta["source"]`, and a note that points there.
- Simulated runs are tagged `simulated` and hidden.
- Runs on Connor's devices are tagged `Connor-devices` (all but the laser sent straight to the
  detector): put it in `TAGS`, or in `tags` of `ManualSettings`, for new ones.

Every save prints the id of the entry. The **Data** cells of the notebook show the newest entry
(`dm.last()`) and how to annotate it: notes, tags, a star, hiding. In a terminal, `datman ls` lists
the entries of this project, `datman show ID` shows one, and `datman note ID TEXT` adds what you
learn later. In Python, `dm.find(...)` searches and `read_table(entry)` returns the table, indexed
by column name: `table["r"]`.

Data taken before datman, in `data/`, was imported by `scripts/migrate_legacy_data.py`; those
entries are tagged `imported`.
