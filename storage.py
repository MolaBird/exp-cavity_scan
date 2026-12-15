"""Scan files: one CSV of data and one JSON of metadata with the same name."""

import csv
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def new_scan_path(directory: str | Path, sample: str, start_thz: float, stop_thz: float) -> Path:
    """<directory>/<date>/<date>_<time>_<sample>_<start>-<stop>THz.csv"""
    now = datetime.now()
    label = re.sub(r"[^\w.-]+", "-", sample).strip("-.") or "unnamed"
    name = f"{now:%Y%m%d_%H%M%S}_{label}_{start_thz:.4f}-{stop_thz:.4f}THz.csv"
    path = Path(directory) / f"{now:%Y%m%d}" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def csv_rows(path: Path, columns: list[str]) -> Iterator[Any]:
    """Yield a function that writes one row to disk immediately. Never overwrites a file."""
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()

        def write(row: dict[str, Any]) -> None:
            writer.writerow(row)
            file.flush()

        yield write


def save_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_scan(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the data, indexed by column name (data["frequency_thz"]), and the metadata."""
    path = Path(path)
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8"))
    return data, json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
