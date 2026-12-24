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
from PIL import Image, ImageGrab

TABLE = "scan.csv"
KINDS = {"laser-scan", "manual-scan", "live-signal", "imported"}  # tags that say what a run is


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


def attach(
    target: dm.Entry | dm.Draft | str,
    *files: str | Path,
    screenshot: bool = False,
    name: str = "",
    notes: str = "",
    store: dm.Store | None = None,
) -> dm.Entry | dm.Draft:
    """Keep more files with a run: files from disk, and with `screenshot` the image in the clipboard
    (Win+Shift+S puts one there).

    A run that is not finished yet (a draft) takes them in, below "extra/". A sealed entry never
    changes: the files become an entry of their own that names it in its metadata, and the run
    gets a note that says where they are. `target` is an entry, a draft or an entry id.
    """
    store = store or dm.store()
    target = store.get(target) if isinstance(target, str) else target
    image = _clipboard_image() if screenshot else None
    image_name = f"screenshot-{datetime.now():%H%M%S}.png"
    if not files and image is None:
        raise ValueError("Give files, or screenshot=True")
    if isinstance(target, dm.Draft):
        for file in files:
            target.add(file, f"extra/{Path(file).name}")
        if image is not None:
            target.put(f"extra/{image_name}", image)
        print(f"Added to draft {target.id}: {', '.join(_names(files, image, image_name))}")
        return target
    entry = store.save(
        name or f"{target.name}: extra files",
        {image_name: image} if image is not None else None,
        files=[Path(file) for file in files],
        meta={"source": [target.id]},
        tags=["extra-files", *(tag for tag in target.tags if tag not in KINDS)],
        notes=notes,
        priority=min(target.priority, 0),  # hidden with a hidden run
        preview=image if image is not None else _first_image(files),
    )
    target.note(f"Extra files in {entry.id}: {', '.join(_names(files, image, image_name))}")
    print(f"Saved as {entry.id}: {entry.name}. Noted in {target.id}")
    return entry


def _clipboard_image() -> Image.Image:
    image = ImageGrab.grabclipboard()
    if isinstance(image, list):  # files copied in the Explorer
        images = [path for path in image if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
        image = Image.open(images[0]) if images else None
    if not isinstance(image, Image.Image):
        raise ValueError("No image in the clipboard: take a screenshot with Win+Shift+S first")
    return image


def _names(files: tuple[str | Path, ...], image: Any, image_name: str) -> list[str]:
    return [Path(file).name for file in files] + ([image_name] if image is not None else [])


def _first_image(files: tuple[str | Path, ...]) -> Path | None:
    return next((Path(f) for f in files if Path(f).suffix.lower() in (".png", ".jpg", ".jpeg")), None)
