"""Instrument interfaces. Vendor SDKs are imported only when a device is opened."""

from typing import Any


def close_all(*devices: Any) -> None:
    """Close every device that is not None, even if one of them fails."""
    for device in devices:
        if device is None:
            continue
        try:
            device.close()
        except Exception as error:
            print(f"Could not close {type(device).__name__}: {error}")
