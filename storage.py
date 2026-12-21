"""Data storage with datman: one sealed entry per run, outside the repository.

The data of a run is `scan.csv` in the entry; settings and results are its metadata.
"""

import csv
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import datman as dm
import numpy as np

TABLE = "scan.csv"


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


def read_table(entry: dm.Entry | str, name: str = TABLE) -> np.ndarray:
    """A CSV of an entry (or entry id), indexed by column name: table["r"]."""
    entry = dm.get(entry) if isinstance(entry, str) else entry
    return np.atleast_1d(np.genfromtxt(entry.path(name), delimiter=",", names=True, encoding="utf-8"))


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
