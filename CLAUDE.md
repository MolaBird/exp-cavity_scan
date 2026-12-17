
# Photonic Crystal Cavity Scan Program

Experiment setup: 

- Positioning: Thorlabs BPC303 controller + MAX311D closed-loop piezo stage
- Frequency scan: to be implemented
- Readout: Zurich intruments MFLI lock-in amplifier (the signal is chopped at ~600 Hz with ref-signal hooked up to ref-input 1)
- Visualization: Thorlabs CS165MU
- PCC: ~50 um long with two grating couplers about 8x8 um on the each end, which is coupled to the input path and output path respectively.

Intended workflow:

1. manual alignment and visual check
2. user setup LIA parameters in the program
3. program hooks up the LIA, visualize the signal, then optimize signal by walking the piezos (range based on the size of grating coupler)
4. user setup cavity scan parameters (freq range, step, avg time, LIA settings), then runs the formal scan
5. the formal scan is visualized in real time, and the data is saved to specified directory with proper names and other meta-data

Programming preference:

- define interfaces for different instruments in separate .py files
- user runs the program in .ipynb file (import updating is tricky there, address it)
- keep the codes light and clear, make annotations concise, typing is preferred
- name variables/functions clear and professional
- functional programming is preferred but necessary classes are also encouraged

Permissions

- Claude has full permission within this folder
- Claude can install/update needed python packages, or uninstall unneeded ones, but be sure to update requirements.txt. If other dependencies other than python packages is needed, ask permission
- Claude should setup git and is allowed to commit changes
