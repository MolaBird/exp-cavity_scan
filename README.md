# Photonic crystal cavity scan

Aligns a photonic crystal cavity with a piezo stage, then records its spectrum with a tunable
laser and a lock-in amplifier. Open `cavity_scan.ipynb` and run it from top to bottom. It starts
with simulated instruments; set `SIMULATE = False` in the Connect cell to use the hardware.

## Setup

1. `pip install -r requirements.txt`, then `datman setup` once on this computer (the data folders on
   this computer and on the network drive). `datman.toml` fixes the project name.
2. Stage: install Thorlabs Kinesis (64-bit), and close its GUI before connecting. Zero the channels in Kinesis after powering up the BPC303. Closing the stage in the notebook ramps its voltages to zero.
3. Lock-in: install LabOne and keep its data server running.
4. Camera: install ThorCam, then install the Python SDK that comes with it. In
   `C:\Program Files\Thorlabs\Scientific Imaging\Scientific Camera Support\Scientific_Camera_Interfaces.zip`,
   extract `SDK\Python Toolkit\thorlabs_tsi_camera_python_sdk_package.zip` and `pip install` that file.

## Files

| File | Purpose |
|---|---|
| `cavity_scan.ipynb` | The workflow |
| `instruments/stage.py` | BPC303 + MAX311D |
| `instruments/lockin.py` | MFLI |
| `instruments/camera.py` | CS165MU |
| `instruments/laser.py` | Interface for the tunable laser, which still needs a driver |
| `instruments/discovery.py` | Lists connected devices and serial numbers |
| `instruments/simulated.py` | Simulated version of every instrument |
| `alignment.py` | Signal optimization |
| `scan.py` | Cavity scan |
| `manual_scan.py` | Manual scan, with the laser current set by hand, until the laser has a driver |
| `storage.py` | Reading the data of an entry, writing rows as they arrive |
| `plotting.py` | Plots and their look: fonts, ticks, colors |
| `analysis/` | Analysis of measured scans, with its own README |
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
  `ManualSettings`, or made from the sample, and is also the title of its plot. "Finish" seals it.
- Simulated runs are tagged `simulated` and hidden.
- Runs on Connor's devices are tagged `Connor-devices` (all but the laser sent straight to the
  detector): put it in `TAGS`, or in `tags` of `ManualSettings`, for new ones.

In a terminal, `datman ls` lists the entries of this project, `datman show ID` shows one, and
`datman note ID TEXT` adds what you learn later. In Python, `dm.find(...)` searches and
`read_table(entry)` returns the table, indexed by column name: `table["r"]`.

Data taken before datman, in `data/`, was imported by `scripts/migrate_legacy_data.py`; those
entries are tagged `imported`.
