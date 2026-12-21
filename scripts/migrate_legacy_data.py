"""Import the runs saved in data/ before datman, with their notes.

Run from the repository root: python scripts/migrate_legacy_data.py [--dry-run]

The notes come from the daily log and from the notes amended on 2026-12-21. Each entry holds the
files as they were recorded (scan.csv, metadata.json), the plot as preview, the notes and the
recorded metadata, with the sample taken from the notes. Runs on Connor's devices are tagged
Connor-devices; runs with the laser sent straight to the detector are not. A run imported already
is skipped, except that it gains the tags it lacks, so the script can be run again.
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
AMENDED = "the notes amended on 2026-12-21"
ANSWERED = "a question answered on 2026-12-21"
DIRECT = "direct"  # the sample of runs with the laser sent straight to the detector, past the chip
CONNOR = "Connor-devices"  # tag of every run that is not DIRECT
TO_DETECTOR = {"path": "laser directly to the detector"}
AT_OBJECTIVE = {"polarizer": "y-polarizer in front of the objective"}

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


def daily_log(section: str) -> str:
    return f"the Daily Log (Notes/Atom-Photonics/Daily Log), {section}"


@dataclass(frozen=True)
class Run:
    stamp: str  # YYYYMMDD_HHMMSS of the legacy file
    name: str
    sample: str
    topic: str  # tag shared by the runs of one investigation
    notes: str
    source: str  # where the notes come from
    setup: dict[str, Any] = field(default_factory=dict)  # explicit in the notes
    priority: int = 0  # 1: starred, -1: hidden

    @property
    def csv(self) -> Path:
        (path,) = (DATA / self.stamp[:8]).glob(f"{self.stamp}_*_manual.csv")
        return path


def tuning(stamp: str, number: int, currents: str) -> Run:
    """One of the four runs that fine-tuned the polarizer on 2026-12-18; the first three are hidden."""
    return Run(stamp, f"S1-D1-waveguide, polarizer tuning {number} of 4, {currents}",
               "S1-D1-waveguide", "fringes",
               f"{MONITOR_SCAN} Minimizing the fringes on S1-D1-waveguide by fine-tuning the "
               f"polarizer, run {number} of 4.",
               AMENDED, {"polarizer": "fine-tuned to minimize the fringes"},
               priority=-1 if number < 4 else 0)


RUNS = [
    Run("20261215_173029", "Full-range test scan, knob in steps of 0.1", "unknown", "cavity-search",
        "Full-range test scan, knob position from 1.00 to 3.90 in steps of 0.1. The current monitor "
        "was not used, so the x-axis is an estimate from the wavelength-current curve of the "
        "nanoplus spec sheet. The file holds 20 points; frequency_thz comes from wavelengths "
        "entered by hand, 2923.0 to 2924.9 nm in steps of 0.1 nm. The device was not noted.",
        AMENDED, priority=-1),
    Run("20261215_173528", "S0.97-DX-M0 manual scan", "S0.97-DX-M0", "cavity-search",
        f"{KNOB_SCAN} A random device with 0 mirror holes from the s=0.97 group, checked before "
        "choosing the candidates. It resembles the intrinsic current-power curve of the laser. "
        "The wavelengths entered during this measurement were wrong: scan.csv is as recorded, "
        "scan_corrected.csv maps them onto the axis of the S1-D2-M8 scan of 19:10 "
        "(corrected_nm = 2918 + 0.48 * (recorded_nm - 2923)).",
        daily_log("2026-12-15, Manual cavity scan attempt: S0.97-DX-M0")),
    Run("20261215_184047", "S1-D1-M8 manual scan", "S1-D1-M8", "cavity-search",
        f"{KNOB_SCAN} {CANDIDATES}",
        daily_log("2026-12-15, Manual cavity scan attempt: S1-D1-M8")),
    Run("20261215_191032", "S1-D2-M8 manual scan 1", "S1-D2-M8", "cavity-search",
        f"{KNOB_SCAN} {CANDIDATES}",
        daily_log("2026-12-15, Manual cavity scan attempt: S1-D2-M8 (exp-1)")),
    Run("20261215_193454", "S1-D2-M8 manual scan 2, backwards", "S1-D2-M8", "cavity-search",
        f"{KNOB_SCAN} {CANDIDATES} Taken after optimizing the alignment, and scanned backwards "
        "(from high to low current).",
        daily_log("2026-12-15, Manual cavity scan attempt: S1-D2-M8 (exp-2)"),
        {"direction": "high to low current"}),
    Run("20261216_185255", "S1-D1-waveguide, current held at 23.8 mA", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} {STATIC} Current at 23.8 mA.",
        daily_log("2026-12-16, Static measurements on S1-D1-waveguide"),
        {"current_held_ma": 23.8}),
    Run("20261216_185530", "S1-D1-waveguide, current held at 69.8 mA", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} {STATIC} Current at 69.8 mA.",
        daily_log("2026-12-16, Static measurements on S1-D1-waveguide"),
        {"current_held_ma": 69.8}),
    Run("20261216_185821", "S1-D1-waveguide, full range, pellicles on", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Scanned across the full range with all pellicles on. Very clear fringes. "
        f"{WAVEGUIDE_SCANS}",
        daily_log("2026-12-16, Scan on S1-D1-waveguide (a)"),
        {"pellicles": "all on"}),
    Run("20261216_191945", "S1-D1-waveguide, 55-60 mA, pellicles on", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Zoomed-in scan from 55-60 mA. Sinusoidal fringes. {WAVEGUIDE_SCANS}",
        daily_log("2026-12-16, Scan on S1-D1-waveguide (b)"),
        {"pellicles": "all on"}),
    Run("20261216_194017", "S1-D1-waveguide, 55-60 mA, pellicles off", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Same as the 55-60 mA scan of 19:19, but with all four pellicles off. "
        f"{WAVEGUIDE_SCANS}",
        daily_log("2026-12-16, Scan on S1-D1-waveguide (c)"),
        {"pellicles": "all four off"}),
    Run("20261216_195913", "S1-D1-M8, full range, pellicles on", "S1-D1-M8", "fringes",
        f"{MONITOR_SCAN} Full-range scan with all pellicles on. On the chip, the device is the "
        "last in the unit, right under the text label. Besides the fringes, the profile is very "
        "different from the waveguide scan (the background curve): a new bump from 50-60 mA, not "
        "in the background, and a raised bump from 70-80 mA compared to the background. "
        "Conclusion: cannot confirm that it is a resonance. Next: heat the sample (water removal) "
        "and see how the bumps change; measure S1-D1-M6 (6 mirror holes).",
        daily_log("2026-12-16, Scan on S1-D1-M8"),
        {"pellicles": "all on"}),
    Run("20261216_210039", "Laser directly to detector, 55-60 mA, no lock-in", "direct", "fringes",
        f"{MONITOR_SCAN} To find the origin of the fringes, the laser was connected directly to "
        "the detector, bypassing the device, and scanned across 55-60 mA. No fringes observed. A "
        "voltage divider was on the lock-in input because of the large input. The lock-in was "
        "off (voltage input averaged), so the lock-in process is still on the suspect list. "
        "Inference: the fringes are likely from the main board, not the detector or laser board.",
        daily_log("2026-12-16, Laser-scan bypassing the device"),
        TO_DETECTOR | {"lockin_input": "through a voltage divider"}),
    Run("20261216_212419", "S1-D1-waveguide, 200 Hz chopper, default position", "S1-D1-waveguide",
        "fringes",
        f"{MONITOR_SCAN} {LOCKIN_TEST} This run: default chopper position (chopping the 4 mm "
        "beam) at 200 Hz.",
        daily_log("2026-12-16, Different lock-in condition (a)"),
        {"chopper_hz": 200, "chopper": "default position, chopping the 4 mm beam"}),
    Run("20261216_212615", "S1-D1-waveguide, 200 Hz chopper, tilted", "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} {LOCKIN_TEST} This run: tilted chopper (still the 4 mm beam) at 200 Hz.",
        daily_log("2026-12-16, Different lock-in condition (b)"),
        {"chopper_hz": 200, "chopper": "tilted, chopping the 4 mm beam"}),
    Run("20261216_213402", "Laser directly to detector, 55-60 mA, no lock-in, test", DIRECT,
        "fringes",
        f"{MONITOR_SCAN} Test scan of the direct coupling from the nanoplus laser to the VIGO "
        "detector, without the lock-in (the voltage input is averaged), through a voltage divider. "
        "The dips at the end are the background, with the signal blocked by hand to verify that it "
        "is actually signal.",
        AMENDED, TO_DETECTOR | {"lockin_input": "through a voltage divider"}, priority=-1),
    Run("20261216_213504", "Laser directly to detector, no lock-in, bad data", DIRECT, "fringes",
        f"{MONITOR_SCAN} Same purpose as the direct-coupling test 20261216-213402, but bad data.",
        AMENDED, TO_DETECTOR, priority=-1),
    Run("20261216_213823", "Laser directly to detector, held at 55 mA, no lock-in, 0.5 s per point",
        DIRECT, "fringes",
        f"{MONITOR_SCAN} Test on the direct coupling from the nanoplus laser to the VIGO detector, "
        "without the lock-in: the current is held at about 55 mA and each point is averaged over "
        "0.5 s. Not described in the notes.",
        ANSWERED, TO_DETECTOR, priority=-1),
    Run("20261216_213913", "Laser directly to detector, held at 55 mA, no lock-in, 3 s per point",
        DIRECT, "fringes",
        f"{MONITOR_SCAN} Test on the direct coupling from the nanoplus laser to the VIGO detector, "
        "without the lock-in: the current is held at about 55 mA and each point is averaged over "
        "3 s. Not described in the notes.",
        ANSWERED, TO_DETECTOR, priority=-1),
    Run("20261216_214104", "S1-D1-waveguide, 55-60 mA, no lock-in, 8 s per point", "S1-D1-waveguide",
        "fringes",
        f"{MONITOR_SCAN} 55-60 mA test scan of S1-D1-waveguide without the lock-in (the voltage "
        "input is averaged), which is much noisier. Each point is averaged over 8 s. The last few "
        "points are the signal blocked by hand, for comparison.",
        AMENDED),
    Run("20261216_215806", "S1-D1-waveguide, 200 Hz chopper at 2 mm beam", "S1-D1-waveguide",
        "fringes",
        f"{MONITOR_SCAN} {LOCKIN_TEST} This run: chopper at the 2 mm beam, at 200 Hz. Finding: "
        "the signal more than doubled when the 2 mm beam is chopped.",
        daily_log("2026-12-16, Different lock-in condition (c)"),
        {"chopper_hz": 200, "chopper": "chopping the 2 mm beam"}),
    Run("20261218_113614", "S1-D1-waveguide, 55-60 mA, chopper at the detection board",
        "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} 55-60 mA scan on S1-D1-waveguide after the chopper head was moved to the "
        "detection board. Fringes persist.",
        AMENDED, {"chopper": "at the detection board"}),
    Run("20261218_114208", "Laser directly to detector, 55-85 mA, through a voltage divider", DIRECT,
        "fringes",
        f"{MONITOR_SCAN} 55-85 mA scan of the direct coupling from the nanoplus laser to the VIGO "
        "detector, after the chopper head was moved. No lock-in applied, but the signal goes "
        "through a voltage divider. The voltage divider might have distorted the signal. The file "
        "holds lock-in readings, with the reference locked at 600 Hz: R stays at 1.60-1.61 mV over "
        "the whole range.",
        AMENDED, TO_DETECTOR | {"chopper": "at the detection board",
                                "lockin_input": "through a voltage divider"}),
    Run("20261218_115250", "Laser directly to detector, 55-60 mA, no voltage divider", DIRECT,
        "fringes",
        f"{MONITOR_SCAN} 55-60 mA scan of the direct coupling from the nanoplus laser to the VIGO "
        "detector, after the chopper head was moved. Lock-in applied, with a small signal (bad "
        "nanoplus coupling) and without the voltage divider. No distortion or fringes.",
        AMENDED, TO_DETECTOR | {"chopper": "at the detection board", "lockin_input": "direct"}),
    Run("20261218_122108", "S1-D1-waveguide, 55-60 mA, after cleaning a dirty mirror",
        "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} S1-D1-waveguide scan after a dirty mirror was cleaned. Fringes persist.",
        AMENDED),
    Run("20261218_141832", "Laser directly to detector, 55-60 mA, y-polarizer at the detector",
        DIRECT, "fringes",
        f"{MONITOR_SCAN} Scan of the direct coupling with a y-polarizer in front of the VIGO "
        "detector, to test whether the fringes come from the polarization rotation of the fiber as "
        "the wavelength changes. No fringes: ruled out.",
        AMENDED, TO_DETECTOR | {"polarizer": "y-polarizer in front of the detector"}),
    Run("20261218_143528", "S1-D1-waveguide, 55-60 mA, y-polarizer at the objective, bad coupling",
        "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} S1-D1-waveguide scan with a y-polarizer in front of the objective. Fringes "
        "persist, but the coupling was bad.",
        AMENDED, AT_OBJECTIVE, priority=-1),
    Run("20261218_153332", "S1-D1-waveguide, full range, y-polarizer at the objective",
        "S1-D1-waveguide", "fringes",
        f"{MONITOR_SCAN} Full-range scan of S1-D1-waveguide with a y-polarizer in front of the "
        "objective. The fringe contrast is reduced a lot. Hypothesis: the fringes are due to the "
        "interference of wrongly polarized light inside the device.",
        AMENDED, AT_OBJECTIVE, priority=1),
    Run("20261218_162450", "S1-D1-M8, full range, y-polarizer at the objective", "S1-D1-M8",
        "fringes",
        f"{MONITOR_SCAN} Full-range scan of S1-D1-M8 with a y-polarizer in front of the objective. "
        "Same profile as the S1-D1-waveguide scan 20261218-153332, but with suppressed TE "
        "transmission.",
        AMENDED, AT_OBJECTIVE),
    Run("20261218_172602", "S1-D1-M0, full range, y-polarizer at the objective", "S1-D1-M0",
        "fringes",
        f"{MONITOR_SCAN} Full-range scan of S1-D1-M0 with a y-polarizer in front of the objective. "
        "Similar profile to the S1-D1-waveguide scan 20261218-153332, but with suppressed TE "
        "transmission. Some distortion is notable around 65-80 mA. The amended notes named "
        "S1-D1-M8; the device recorded at measurement time, S1-D1-M0, was confirmed on 2026-12-21.",
        AMENDED, AT_OBJECTIVE),
    tuning("20261218_180232", 1, "55-60 mA"),
    tuning("20261218_180721", 2, "55-60 mA"),
    tuning("20261218_181006", 3, "55-60 mA"),
    tuning("20261218_181339", 4, "65-70 mA"),
]


def entry_for(run: Run) -> dict[str, Any]:
    """Everything dm.save needs for one run."""
    corrected = run.stamp == "20261215_173528"  # its originals are in data/20261215/original/
    original = run.csv.parent / "original" / run.csv.name if corrected else run.csv
    recorded = json.loads(original.with_suffix(".json").read_text(encoding="utf-8"))
    meta = {key: value for key, value in recorded.items() if key != "notes"}
    meta |= {"sample": run.sample, "imported_from": relative(run.csv)}
    if run.setup:
        meta["setup"] = run.setup
    files = {"scan.csv": original, "metadata.json": original.with_suffix(".json")}
    if corrected:
        files["scan_corrected.csv"] = run.csv
        meta["wavelength_correction"] = json.loads(run.csv.with_suffix(".json").read_text())[
            "wavelength_correction"
        ]
    recorded_note = f" and the note '{recorded['notes']}'" if recorded.get("notes") else ""
    notes = (
        f"{run.notes}\n\nFrom {run.source}. Imported from {relative(run.csv)}, where the program "
        f"recorded the sample as '{recorded['sample']}'{recorded_note}."
    )
    return {
        "name": run.name,
        "files": files,
        "meta": meta,
        "tags": ["imported", "manual-scan", run.topic, *([] if run.sample == DIRECT else [CONNOR])],
        "notes": notes,
        "priority": run.priority,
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
        arguments = entry_for(run)
        marker = {1: "  (starred)", -1: "  (hidden)"}.get(run.priority, "")
        found = store.find(where={"imported_from": relative(run.csv)}, hidden=True)
        if found:
            missing = sorted(set(arguments["tags"]) - set(found[0].tags))
            if missing and not dry_run:
                found[0].tag(*missing)
            action = ("would tag" if dry_run else "tagged") if missing else "exists"
            print(f"{action:<9} {found[0].id}  {run.name}  {' '.join(missing)}".rstrip())
            continue
        if dry_run:
            print(f"would add {arguments['created']}  {run.name}  {arguments['tags']}{marker}")
            continue
        entry = store.save(**arguments)
        problems = entry.verify()
        for name, path in arguments["files"].items():
            if sha256(entry.path(name)) != sha256(path):
                problems.append(f"{name} differs from {relative(path)}")
        print(f"imported  {entry.id}  {run.name}{marker}" + (f"  PROBLEMS: {problems}" if problems else ""))

    imported = {run.csv for run in RUNS}
    rest = sorted(p for p in DATA.glob("*/*.csv") if p not in imported)
    print(f"\nNot imported ({len(rest)}): no notes")
    for path in rest:
        recorded = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        print(f"  {relative(path)}  sample={recorded.get('sample')!r}  notes={recorded.get('notes')!r}")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
