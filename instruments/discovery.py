"""List the connected instruments and their serial numbers."""

from instruments.camera import find_cameras
from instruments.lockin import find_lockins
from instruments.stage import find_stages

FINDERS = {"Stage": find_stages, "Lock-in": find_lockins, "Camera": find_cameras}


def list_devices() -> None:
    """Print every device found. One failing SDK does not hide the others."""
    for kind, find in FINDERS.items():
        try:
            found = find()
        except Exception as error:
            print(f"{kind:8} search failed: {error}")
            continue
        for serial, info in found.items():
            print(f"{kind:8} {serial:12} {info}")
        if not found:
            print(f"{kind:8} none found: check its power and cable")
