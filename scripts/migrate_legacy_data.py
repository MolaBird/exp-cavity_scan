"""Import the runs saved in data/ before datman, with their notes from the daily log.

Run from the repository root: python scripts/migrate_legacy_data.py [--dry-run]

Only runs that the daily log describes are imported; the others are listed at the end. Each entry
holds the files as they were recorded (scan.csv, metadata.json), the plot as preview, the log's
text as notes and the recorded metadata, with the sample taken from the log. A run that was
imported already is skipped, so the script can be run again.
"""

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import datman as dm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOG = "Daily Log (Notes/Atom-Photonics/Daily Log)"

KNOB_SCAN = (
    "Manual scan: laser current set by hand with the knob of the laser box, in steps of 0.02 knob "
    "turns (about 0.46 mA). The current is read from the front-panel display. frequency_thz comes "
    "from a wavelength entered by hand, a linear rough estimate from the nanoplus spec sheet (knob 1.00: "
    "23.8 mA, 2918 nm; knob 3.90: 90.5 mA, 2925 nm), not a measured value."
)
MONITOR_SCAN = (
    "Manual scan: laser current set by hand, read from the current monitor port of the laser box "
    "on Aux Input 1 (0.01 V per mA)."
)
CANDIDATES = "One of the two closest resonance candidates in the FDTD simulation of Connor's design."
STATIC = (
    "Static measurement: the current is held constant. No fringe is observed. Inference: the fringe "
    "is not from the environment, likely from the setup itself."
)
WAVEGUIDE_SCANS = (
    "Observations over the S1-D1-waveguide scans: fringes get larger with increasing current/output "
    "power; the fringe period gets slightly smaller with increasing current/wavelength; fringes "
    "have a very clear sinusoidal shape, and they do not seem to relate to the pellicles. "
    "Inference: the fringes are likely due to interference in the optics; the pellicles give it a "
    "phase shift; the decreasing period could be the nonlinearity of the wavelength-frequency "
    "conversion. Note: scanned in one direction, the curve is smooth; scanned back and forth "
    "randomly, abnormal jumps are seen (cause not known yet)."
)
LOCKIN_TEST = (
    "To rule out the lock-in as the source of the fringes, the modulation was changed from 650 Hz "
    "to 200 Hz, then the chopper head was moved to different positions, all on S1-D1-waveguide "
    "around 55-60 mA. The fringes persist and their period did not change."
)


@dataclass(frozen=True)
class Run:
    stamp: str  # YYYYMMDD_HHMMSS of the legacy file
    name: str
    sample: str
    topic: str  # tag shared by the runs of one investigation
    notes: str
    log_section: str
    setup: dict[str, Any] = field(default_factory=dict)  # explicit in the log

    @property
    def csv(self) -> Path:
        return DATA / self.stamp[:8] / f"{self.stamp}_test-device_manual.csv"


RUNS = [
    Run("20261215_173528", "S0.97-DX-M0 manual scan", "S0.97-DX-M0", "cavity-search",
        f"{KNOB_SCAN} A random device with 0 mirror holes from the s=0.97 group, checked before "
        "choosing the candidates. It resembles the intrinsic current-power curve of the laser. "
        "The wavelengths entered during this measurement were wrong: scan.csv is as recorded, "
        "scan_corrected.csv maps them onto the axis of the S1-D2-M8 scan of 19:10 "
        "(corrected_nm = 2918 + 0.48 * (recorded_nm - 2923)).",
        "2026-12-15, Manual cavity scan attempt: S0.97-DX-M0"),
    Run("20261215_184047", "S1-D1-M8 manual scan", "S1-D1-M8", "cavity-search",
        f"{KNOB_SCAN} {CANDIDATES}",
        "2026-12-15, Manual cavity scan attempt: S1-D1-M8"),
    Run("20261215_191032", "S1-D2-M8 manual scan 1", "S1-D2-M8", "cavity-search",
        f"{KNOB_SCAN} {CANDIDATES}",
        "2026-12-15, Manual cavity scan attempt: S1-D2-M8 (exp-1)"),
    Run("20261215_193454", "S1-D2-M8 manual scan 2, backwards", "S1-D2-M8", "cavity-search",
        f"{KNOB_SCAN} {CANDIDATES} Taken after optimizing the alignment, and scanned backwards "
        "(from high to low current).",
        "2026-12-15, Manual cavity scan attempt: S1-D2-M8 (exp-2)",
        {"direction": "high to low current"}),
    Run("20261216_185255", "S1-D1-waveguide, current held at 23.8 mA", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} {STATIC} Current at 23.8 mA.",
        "2026-12-16, Static measurements on S1-D1-waveguide",
        {"current_held_ma": 23.8}),
    Run("20261216_185530", "S1-D1-waveguide, current held at 69.8 mA", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} {STATIC} Current at 69.8 mA.",
        "2026-12-16, Static measurements on S1-D1-waveguide",
        {"current_held_ma": 69.8}),
    Run("20261216_185821", "S1-D1-waveguide, full range, pellicles on", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Scanned across the full range with all pellicles on. Very clear fringes. "
        f"{WAVEGUIDE_SCANS}",
        "2026-12-16, Scan on S1-D1-waveguide (a)",
        {"pellicles": "all on"}),
    Run("20261216_191945", "S1-D1-waveguide, 55-60 mA, pellicles on", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Zoomed-in scan from 55-60 mA. Sinusoidal fringes. {WAVEGUIDE_SCANS}",
        "2026-12-16, Scan on S1-D1-waveguide (b)",
        {"pellicles": "all on"}),
    Run("20261216_194017", "S1-D1-waveguide, 55-60 mA, pellicles off", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Same as the 55-60 mA scan of 19:19, but with all four pellicles off. "
        f"{WAVEGUIDE_SCANS}",
        "2026-12-16, Scan on S1-D1-waveguide (c)",
        {"pellicles": "all four off"}),
    Run("20261216_195913", "S1-D1-M8, full range, pellicles on", "S1-D1-M8", "fringes",
        f"{MONITOR_SCAN} Full-range scan with all pellicles on. On the chip, the device is the "
        "last in the unit, right under the text label. Besides the fringes, the profile is very "
        "different from the waveguide scan (the background curve): a new bump from 50-60 mA, not "
        "in the background, and a raised bump from 70-80 mA compared to the background. "
        "Conclusion: cannot confirm that it is a resonance. Next: heat the sample (water removal) "
        "and see how the bumps change; measure S1-D1-M6 (6 mirror holes).",
        "2026-12-16, Scan on S1-D1-M8",
        {"pellicles": "all on"}),
    Run("20261216_210039", "Laser directly to detector, 55-60 mA, no lock-in", "direct", "fringes",
        f"{MONITOR_SCAN} To find the origin of the fringes, the laser was connected directly to "
        "the detector, bypassing the device, and scanned across 55-60 mA. No fringes observed. A "
        "voltage divider was on the lock-in input because of the large input. The lock-in was "
        "off (voltage input averaged), so the lock-in process is still on the suspect list. "
        "Inference: the fringes are likely from the main board, not the detector or laser board.",
        "2026-12-16, Laser-scan bypassing the device",
        {"path": "laser directly to the detector", "lockin_input": "through a voltage divider"}),
    Run("20261216_212419", "S1-D1-waveguide, 200 Hz chopper, default position", "S1-D1-waveguide",
        "fringes",
        f"{MONITOR_SCAN} {LOCKIN_TEST} This run: default chopper position (chopping the 4 mm "
        "beam) at 200 Hz.",
        "2026-12-16, Different lock-in condition (a)",
        {"chopper_hz": 200, "chopper": "default position, chopping the 4 mm beam"}),
    Run("20261216_212615", "S1-D1-waveguide, 200 Hz chopper, tilted", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} {LOCKIN_TEST} This run: tilted chopper (still the 4 mm beam) at 200 Hz.",
        "2026-12-16, Different lock-in condition (b)",
        {"chopper_hz": 200, "chopper": "tilted, chopping the 4 mm beam"}),
    Run("20261216_215806", "S1-D1-waveguide, 200 Hz chopper at 2 mm beam", "S1-D1-waveguide",
        "fringes",
        f"{MONITOR_SCAN} {LOCKIN_TEST} This run: chopper at the 2 mm beam, at 200 Hz. Finding: "
        "the signal more than doubled when the 2 mm beam is chopped.",
        "2026-12-16, Different lock-in condition (c)",
        {"chopper_hz": 200, "chopper": "chopping the 2 mm beam"}),
]


def entry_for(run: Run) -> dict[str, Any]:
    """Everything dm.save needs for one run."""
    corrected = run.stamp == "20261215_173528"  # its originals are in data/20261215/original/
    source = run.csv.parent / "original" / run.csv.name if corrected else run.csv
    recorded = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    meta = {key: value for key, value in recorded.items() if key != "notes"}
    meta |= {"sample": run.sample, "imported_from": relative(run.csv)}
    if run.setup:
        meta["setup"] = run.setup
    files = {"scan.csv": source, "metadata.json": source.with_suffix(".json")}
    if corrected:
        files["scan_corrected.csv"] = run.csv
        meta["wavelength_correction"] = json.loads(run.csv.with_suffix(".json").read_text())[
            "wavelength_correction"
        ]
    notes = (
        f"{run.notes}\n\nFrom the {LOG}, {run.log_section}. Imported from {relative(run.csv)}; "
        "the program recorded the sample as 'test-device', the sample here is from the log."
    )
    return {
        "name": run.name,
        "files": files,
        "meta": meta,
        "tags": ["imported", "manual-scan", run.topic],
        "notes": notes,
        "preview": run.csv.with_suffix(".png"),
        "created": recorded["started"],
    }


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(dry_run: bool) -> None:
    store = dm.store()
    for run in RUNS:
        found = store.find(where={"imported_from": relative(run.csv)}, hidden=True)
        if found:
            print(f"exists    {found[0].id}  {run.name}")
            continue
        arguments = entry_for(run)
        if dry_run:
            print(f"would add {arguments['created']}  {run.name}  {sorted(arguments['tags'])}")
            continue
        entry = store.save(**arguments)
        problems = entry.verify()
        for name, source in arguments["files"].items():
            if sha256(entry.path(name)) != sha256(source):
                problems.append(f"{name} differs from {relative(source)}")
        print(f"imported  {entry.id}  {run.name}" + (f"  PROBLEMS: {problems}" if problems else ""))

    imported = {run.csv for run in RUNS}
    rest = sorted(p for p in DATA.glob("*/*.csv") if p not in imported)
    print(f"\nNot imported ({len(rest)}): no explanation in the daily log")
    for path in rest:
        recorded = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        print(f"  {relative(path)}  sample={recorded.get('sample')!r}  notes={recorded.get('notes')!r}")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
