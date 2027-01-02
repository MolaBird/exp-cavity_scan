"""Camera: Thorlabs CS165MU (Zelux, monochrome), through the SDK that comes with ThorCam.

Only one program can hold the camera: ThorCam must not have it open meanwhile.
"""

import os
from typing import Any, Protocol

import numpy as np

THORCAM_DIR = r"C:\Program Files\Thorlabs\Scientific Imaging\ThorCam"
TRIGGER_ATTEMPTS = 3  # about one trigger in a thousand gives no frame; the next one does


class Camera(Protocol):
    exposure_ms: float
    gain_db: float
    max_value: int  # of a pixel: an image that reaches it is saturated

    def snapshot(self) -> np.ndarray:
        """Take one new image, shape (height, width)."""
    def describe(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class ThorCamera:
    """Software-triggered camera, so each snapshot is a fresh frame."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        exposure_ms: float = 10.0,
        gain_db: float = 0.0,
        dll_dir: str = THORCAM_DIR,
    ) -> None:
        self._camera: Any = None
        self._sdk = _open_sdk(dll_dir)
        try:
            found = list(self._sdk.discover_available_cameras())
            if not found or (serial is not None and serial not in found):
                raise ConnectionError(f"Cannot open camera {serial or '(any)'}; found {found}")
            self.serial = serial or found[0]
            self._camera = self._sdk.open_camera(self.serial)
            self._camera.frames_per_trigger_zero_for_unlimited = 1
            self.exposure_ms = exposure_ms
            self.gain_db = gain_db
            if self._camera.gain_range.max > 0:
                self._camera.gain = self._camera.convert_decibels_to_gain(gain_db)
            self.max_value = 2 ** int(self._camera.bit_depth) - 1
            self._camera.arm(2)
        except Exception:
            self.close()
            raise

    @property
    def exposure_ms(self) -> float:
        return self._camera.exposure_time_us / 1000

    @exposure_ms.setter
    def exposure_ms(self, value: float) -> None:
        self._camera.exposure_time_us = round(value * 1000)
        self._camera.image_poll_timeout_ms = round(value) + 500

    def snapshot(self) -> np.ndarray:
        for _ in range(TRIGGER_ATTEMPTS):
            self._camera.issue_software_trigger()
            frame = self._camera.get_pending_frame_or_null()
            if frame is not None:
                return np.copy(frame.image_buffer)  # the SDK reuses its buffer
        raise TimeoutError(f"No frame received from the camera for {TRIGGER_ATTEMPTS} triggers")

    def describe(self) -> dict[str, Any]:
        return {"model": "CS165MU", "id": self.serial, "simulated": False}

    def close(self) -> None:
        if self._camera is not None:
            if self._camera.is_armed:
                self._camera.disarm()
            self._camera.dispose()
            self._camera = None
        if self._sdk is not None:
            self._sdk.dispose()
            self._sdk = None


def find_cameras() -> dict[str, str]:
    """Map the serial number of every camera to a description, opening each one briefly."""
    with _open_sdk(THORCAM_DIR) as sdk:
        return {serial: _camera_info(sdk, serial) for serial in sdk.discover_available_cameras()}


def _camera_info(sdk: Any, serial: str) -> str:
    try:
        with sdk.open_camera(serial) as camera:
            width, height = camera.sensor_width_pixels, camera.sensor_height_pixels
            return f"{camera.model}, {width} x {height} pixels, available"
    except Exception:
        return "already open in ThorCam, a notebook or another program"


def _open_sdk(dll_dir: str) -> Any:
    """Only one SDK can be open at a time in a process."""
    if not os.path.isdir(dll_dir):
        raise ImportError(f"ThorCam not found in {dll_dir}")
    os.add_dll_directory(dll_dir)
    if dll_dir not in os.environ["PATH"]:
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ["PATH"]
    from thorlabs_tsi_sdk.tl_camera import TLCameraSDK

    return TLCameraSDK()
