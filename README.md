# Photonic crystal cavity scan

Aligns a photonic crystal cavity with a piezo stage, then records its spectrum with a tunable
laser and a lock-in amplifier. Open `cavity_scan.ipynb` and run it from top to bottom. It starts
with simulated instruments; set `SIMULATE = False` in the Connect cell to use the hardware.

## Setup

1. `pip install -r requirements.txt`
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
| `storage.py` | File names, saving and loading |
| `plotting.py` | Live plots |
| `analysis/` | Analysis of measured scans, with its own README |
| `tests/` | Hardware-free tests: `python -m unittest` |

## Data

Each scan writes three files with the same name to `data/<date>/`:

- `.csv`: one row per frequency, with X, Y and R in V or A (rms)
- `.json`: sample, notes, status, all settings, stage position and instruments
- `.png`: the final plot

`load_scan(path)` returns the data and the metadata.
