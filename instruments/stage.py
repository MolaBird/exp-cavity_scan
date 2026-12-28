"""Piezo stage: Thorlabs BPC303 controller + MAX311D closed-loop stage."""

import ctypes
import math
import sys
import time
import winreg
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple, Protocol

KINESIS_DIR = r"C:\Program Files\Thorlabs\Kinesis"
BPC303_PREFIX = "71"  # first digits of every BPC303 serial number
THORLABS_USB_ID = r"USB\VID_0403&PID_FAF0"  # shared by all Thorlabs motion controllers
POLL_INTERVAL_S = 0.05
RAMP_STEP_V = 5.0  # largest voltage step when ramping down on close
ZERO_TOLERANCE_V = 0.5
ZERO_TIMEOUT_S = 60.0  # the controller's zeroing routine takes about 25 s

Axis = Literal["x", "y", "z"]


class Position(NamedTuple):
    """Stage coordinates in um."""

    x: float
    y: float
    z: float


class Stage(Protocol):
    travel: Position  # upper limit of each axis; the lower limit is 0

    @property
    def position(self) -> Position: ...
    def move_to(self, target: Position) -> None:
        """Move and block until the stage has settled."""
    def describe(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


def check_travel(target: Position, travel: Position) -> None:
    for axis, value, limit in zip(Position._fields, target, travel):
        if not 0 <= value <= limit:
            raise ValueError(f"{axis} = {value:.3f} um is outside 0-{limit:.3f} um")


def center(stage: Stage) -> None:
    """Move to mid-travel, which leaves equal room to walk in every direction."""
    stage.move_to(Position(*(limit / 2 for limit in stage.travel)))


class PiezoStage:
    """BPC303 in closed loop, with channels 1, 2, 3 mapped to x, y, z.

    Opening holds the current position. Closing ramps the voltages to zero, zeroes
    the position sensors and switches the channels off, so the stage retracts and the
    alignment is lost. A zeroed sensor reads 0 um at 0 V, which puts the whole travel
    within the 75 V of the piezos. The controller forgets the zero when it is switched
    off, so opening zeroes as well if that has happened.
    """

    def __init__(
        self,
        serial: str | None = None,
        *,
        tolerance_um: float = 0.05,
        timeout_s: float = 5.0,
        kinesis_dir: str = KINESIS_DIR,
    ) -> None:
        self._api = _load_kinesis(kinesis_dir)
        self._tolerance_um = tolerance_um
        self._timeout_s = timeout_s
        self._channels: list[Any] = []
        self._device: Any = None
        self.serial = _select_serial(self._api, serial)
        try:
            self._device = self._api.BenchtopPiezo.CreateBenchtopPiezo(self.serial)
            self._device.Connect(self.serial)
            self._channels = [self._open_channel(n) for n in (1, 2, 3)]
            self.travel = Position(*(_to_float(c.GetMaxTravel()) for c in self._channels))
            if min(self.travel) <= 0:
                raise ConnectionError(f"No closed-loop travel reported: {self.travel}")
            if not all(c.Status.IsZeroed for c in self._channels):
                self._zero()
            self._close_loop()
        except Exception:
            self.close()
            raise

    @property
    def position(self) -> Position:
        return Position(*(_to_float(c.GetPosition()) for c in self._channels))

    def move_to(self, target: Position) -> None:
        check_travel(target, self.travel)
        for channel, value in zip(self._channels, target):
            channel.SetPosition(self._api.Decimal(float(value)))
        deadline = time.monotonic() + self._timeout_s
        time.sleep(2 * POLL_INTERVAL_S)  # let the polled position refresh
        while max(abs(a - b) for a, b in zip(self.position, target)) > self._tolerance_um:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Stage did not settle at {target}; it is at {self.position}")
            time.sleep(POLL_INTERVAL_S)

    def describe(self) -> dict[str, Any]:
        return {"model": "BPC303 + MAX311D", "id": self.serial, "simulated": False}

    def close(self) -> None:
        try:
            self._power_down()
        finally:
            for channel in self._channels:
                channel.StopPolling()
            self._channels = []
            if self._device is not None:
                self._device.Disconnect(True)
                self._device = None

    def _power_down(self) -> None:
        """Zero the stage, then remove power from the actuators."""
        if not self._channels:
            return
        try:
            self._zero()
        finally:
            left = [_to_float(c.GetOutputVoltage()) for c in self._channels]
            for channel in self._channels:
                channel.DisableDevice()
        if max(abs(v) for v in left) > ZERO_TOLERANCE_V:
            raise RuntimeError(f"Piezo voltages were {left} V before the channels were switched off")

    def _zero(self) -> None:
        """Ramp the voltages down in open loop, then let the controller zero the position sensors.

        Its routine makes the reading at 0 V the new 0 um, and would drop the voltages at once.
        """
        start = [_to_float(c.GetOutputVoltage()) for c in self._channels]
        for channel in self._channels:
            channel.SetPositionControlMode(self._api.OpenLoop)
        steps = max(1, math.ceil(max(abs(v) for v in start) / RAMP_STEP_V))
        for step in reversed(range(steps)):
            for channel, volts in zip(self._channels, start):
                channel.SetOutputVoltage(self._api.Decimal(volts * step / steps))
            time.sleep(POLL_INTERVAL_S)
        for channel in self._channels:
            channel.SetZero()
        deadline = time.monotonic() + ZERO_TIMEOUT_S
        for running in (True, False):  # the routine starts, then ends
            while any(bool(c.Status.IsZeroing) != running for c in self._channels):
                if time.monotonic() > deadline:
                    raise TimeoutError("The controller did not finish zeroing the position sensors")
                time.sleep(POLL_INTERVAL_S)

    def _open_channel(self, number: int) -> Any:
        channel = self._device.GetChannel(number)
        if not channel.IsSettingsInitialized():
            channel.WaitForSettingsInitialized(10_000)
        channel.StartPolling(int(POLL_INTERVAL_S * 1000))
        time.sleep(0.25)
        channel.EnableDevice()
        time.sleep(0.25)
        channel.GetPiezoConfiguration(channel.DeviceID)  # loads the real-world unit scaling
        return channel

    def _close_loop(self) -> None:
        """Enter closed loop at the current position instead of at a stale setpoint."""
        held = Position(*(min(max(p, 0.0), t) for p, t in zip(self.position, self.travel)))
        for channel in self._channels:
            channel.SetPositionControlMode(self._api.CloseLoop)
        self.move_to(held)


def find_stages() -> dict[str, str]:
    """Map the serial number of every Thorlabs motion controller to a description.

    Kinesis only lists free controllers, so the serial numbers come from Windows.
    """
    serials = _usb_serials()
    free = _kinesis_serials(_load_kinesis(KINESIS_DIR)) if serials else []
    return {
        serial: ("BPC30x piezo controller" if serial.startswith(BPC303_PREFIX) else "other model")
        + (", available" if serial in free else ", already open in a notebook or program")
        for serial in serials
    }


def _usb_serials() -> list[str]:
    """Serial numbers of the Thorlabs motion controllers that are plugged in now."""
    try:
        path = rf"SYSTEM\CurrentControlSet\Enum\{THORLABS_USB_ID}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            known = [winreg.EnumKey(key, i) for i in range(winreg.QueryInfoKey(key)[0])]
    except FileNotFoundError:  # none was ever plugged in
        return []
    locate = ctypes.windll.cfgmgr32.CM_Locate_DevNodeW  # returns 0 for present devices
    node = ctypes.c_ulong()
    return [s for s in known if locate(ctypes.byref(node), rf"{THORLABS_USB_ID}\{s}", 0) == 0]


def _to_float(value: Any) -> float:
    return float(str(value))  # System.Decimal has no direct float conversion


def _kinesis_serials(api: SimpleNamespace) -> list[str]:
    api.DeviceManagerCLI.BuildDeviceList()
    return [str(serial) for serial in api.DeviceManagerCLI.GetDeviceList()]


def _select_serial(api: SimpleNamespace, serial: str | None) -> str:
    found = [s for s in _kinesis_serials(api) if s.startswith(BPC303_PREFIX)]
    if serial is None and len(found) == 1:
        return found[0]
    if serial not in found:
        raise ConnectionError(
            f"Cannot select BPC303 {serial or '(no serial given)'}; available: {found}. "
            "find_stages() also shows controllers that are already open."
        )
    return serial


def _load_kinesis(kinesis_dir: str) -> SimpleNamespace:
    import clr

    if kinesis_dir not in sys.path:
        sys.path.append(kinesis_dir)
    for name in ("DeviceManagerCLI", "GenericPiezoCLI", "Benchtop.PiezoCLI"):
        try:
            clr.AddReference(f"Thorlabs.MotionControl.{name}")
        except Exception as error:
            raise ImportError(f"Kinesis (64-bit) not found in {kinesis_dir}") from error

    from System import Decimal
    from Thorlabs.MotionControl.Benchtop.PiezoCLI import BenchtopPiezo
    from Thorlabs.MotionControl.DeviceManagerCLI import DeviceManagerCLI
    from Thorlabs.MotionControl.GenericPiezoCLI import Piezo

    return SimpleNamespace(
        Decimal=Decimal,
        BenchtopPiezo=BenchtopPiezo,
        DeviceManagerCLI=DeviceManagerCLI,
        CloseLoop=Piezo.PiezoControlModeTypes.CloseLoop,
        OpenLoop=Piezo.PiezoControlModeTypes.OpenLoop,
    )
