# Photonic crystal cavity scan

Aligns a photonic crystal cavity with a piezo stage, then records its spectrum with a tunable
laser and a lock-in amplifier. Open `cavity_scan.ipynb` and run it from top to bottom. It starts
with simulated instruments; set `SIMULATE = False` in the Connect cell to use the hardware.

## Setup

1. `pip install -r requirements.txt`, then `datman setup` once on this computer (the data folders on
   this computer and on the network drive). `datman.toml` fixes the project name.
2. Stage: install Thorlabs Kinesis (64-bit), and close its GUI before connecting. Zero the channels in Kinesis after powering up the BPC303. Closing the stage in the notebook ramps its voltages to zero.
3. Lock-in: install LabOne and keep its data server running.
4. Camera: use ThorCam on its own; the program does not control the camera.

## Files

| File | Purpose |
|---|---|
| `cavity_scan.ipynb` | The workflow |
| `instruments/stage.py` | BPC303 + MAX311D |
| `instruments/lockin.py` | MFLI |
| `instruments/laser.py` | Interface for the tunable laser, which still needs a driver |
| `instruments/discovery.py` | Lists connected devices and serial numbers |
| `instruments/simulated.py` | Simulated version of every instrument |
| `alignment.py` | Signal optimization: walks the chip axes y, x, z in turn, as by hand |
| `live_signal.py` | Live signal with its distribution; keeps the trace if asked |
| `fringes.py` | The fringes of the objective's stray beam: scan along chip z, and two cures, the 1:2:1 average over three heights and the dither of chip z (with its speed test) |
| `scan.py` | Cavity scan |
| `manual_scan.py` | Manual scan, with the laser current set by hand, until the laser has a driver |
| `storage.py` | Reading the data of an entry, writing rows as they arrive, attaching files |
| `plotting.py` | Plots and their look: fonts, ticks, colors. Live plots draw in a thread of their own |
| `scripts/` | One-off jobs, such as the import of the data taken before datman |
| `tests/` | Hardware-free tests: `python -m unittest` |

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
- **Fringes along chip z** (`height_scan`): tagged `height-scan` and `fringes`; R at a fixed current
  against chip z, with the period and amplitude of the fringes, and what the 1:2:1 average leaves, in
  its metadata. A manual scan with `height_step_um` keeps R of each height in `r_minus`, `r_center`,
  `r_plus`, and their 1:2:1 average in `x`, `y`, `r`. With `dither_um` (either), chip z was shaken
  while reading: `meta["dither"]` holds the sine as played, the scan is also tagged `dither`.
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
