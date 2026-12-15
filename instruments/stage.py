"""Piezo stage: Thorlabs BPC303 controller + MAX311D closed-loop stage."""

import sys
import time
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple, Protocol

KINESIS_DIR = r"C:\Program Files\Thorlabs\Kinesis"
BPC303_PREFIX = "71"  # first digits of every BPC303 serial number
POLL_INTERVAL_S = 0.05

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

    Opening holds the current position. Closing leaves the channels enabled,
    so the alignment survives a disconnect.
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
        for channel in self._channels:
            channel.StopPolling()
        self._channels = []
        if self._device is not None:
            self._device.Disconnect(True)
            self._device = None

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


def _to_float(value: Any) -> float:
    return float(str(value))  # System.Decimal has no direct float conversion


def _select_serial(api: SimpleNamespace, serial: str | None) -> str:
    api.DeviceManagerCLI.BuildDeviceList()
    found = [str(s) for s in api.DeviceManagerCLI.GetDeviceList()]
    found = [s for s in found if s.startswith(BPC303_PREFIX)]
    if serial is None and len(found) == 1:
        return found[0]
    if serial not in found:
        raise ConnectionError(f"Cannot select BPC303 {serial or '(no serial given)'}; found {found}")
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
    )
