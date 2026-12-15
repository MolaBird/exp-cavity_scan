"""Lock-in amplifier: Zurich Instruments MFLI with an external chopper reference."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import numpy as np

TRIGGER_INPUT_1 = 2  # demods/n/adcselect value of "Trigger Input 1"
INPUT_SELECT = {"voltage": 0, "current": 1}

# Time constants needed to settle to 99 %, for filter orders 1 to 8
SETTLING_99 = (4.61, 6.64, 8.41, 10.05, 11.60, 13.11, 14.57, 16.00)


@dataclass(frozen=True)
class LockInSettings:
    signal_input: Literal["voltage", "current"] = "voltage"
    input_range: float | None = None  # V or A; None runs auto-range once
    time_constant_s: float = 0.03
    filter_order: int = 4  # 1-8, 6 dB/oct each
    sinc_filter: bool = False
    sample_rate_hz: float = 1000.0
    ac_coupling: bool = True  # voltage input only
    differential: bool = False  # voltage input only
    impedance_50_ohm: bool = False  # voltage input only

    def __post_init__(self) -> None:
        if not 1 <= self.filter_order <= 8:
            raise ValueError("filter_order must be 1 to 8")
        if self.time_constant_s <= 0 or self.sample_rate_hz <= 0:
            raise ValueError("time_constant_s and sample_rate_hz must be positive")

    @property
    def settling_time_s(self) -> float:
        return SETTLING_99[self.filter_order - 1] * self.time_constant_s

    @property
    def unit(self) -> str:
        return "V" if self.signal_input == "voltage" else "A"


@dataclass(frozen=True)
class Reading:
    """Demodulated signal (rms), averaged over the samples of one read."""

    x: float
    y: float
    r_std: float  # spread of R between samples, not the error of the mean
    reference_hz: float
    overload: bool

    @property
    def r(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def phase_deg(self) -> float:
        return math.degrees(math.atan2(self.y, self.x))


class LockIn(Protocol):
    settings: LockInSettings

    def configure(self, settings: LockInSettings) -> None:
        """Apply settings and block until the reference is locked."""
    def read(self, average_time_s: float, *, settle: bool = False) -> Reading:
        """Average new samples; `settle` first waits for the filter to settle."""
    def describe(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


def find_lockins() -> dict[str, str]:
    """Map the ID of every Zurich Instruments device on USB or the network to a description."""
    from zhinst.core import ziDiscovery

    discovery = ziDiscovery()
    found = {}
    for device_id in discovery.findAll():
        info = discovery.get(device_id)
        state = "available" if info["available"] else f"in use by {info['owner'] or 'a server'}"
        found[info["deviceid"].lower()] = (
            f"{info['devicetype']}, {state}, address {info['serveraddress']}"
        )
    return found


def average_samples(
    x: np.ndarray, y: np.ndarray, reference_hz: np.ndarray, *, overload: bool
) -> Reading:
    """Average X and Y rather than R, which is biased upwards by noise."""
    return Reading(
        x=float(np.mean(x)),
        y=float(np.mean(y)),
        r_std=float(np.std(np.hypot(x, y))),
        reference_hz=float(np.mean(reference_hz)),
        overload=overload,
    )


class MFLI:
    """Demodulator 1 measures the signal; demodulator 2 tracks the reference."""

    def __init__(self, device_id: str, *, host: str = "localhost", port: int = 8004) -> None:
        from zhinst.toolkit import Session

        self.device_id = device_id.lower()
        self._session = Session(host, port)
        try:
            # Automatic selection picks PCIe, which only the embedded server can use
            interface = "1GbE" if host in ("localhost", "127.0.0.1") else None
            self._device = self._session.connect_device(self.device_id, interface=interface)
        except (KeyError, RuntimeError) as error:
            raise ConnectionError(
                f"{self.device_id} is not available from the data server at {host}. If it is in "
                f"use by its embedded server, pass host='mf-{self.device_id}'."
            ) from error
        self._sample_path = f"/{self.device_id}/demods/0/sample"
        self.settings = LockInSettings()

    def configure(self, settings: LockInSettings) -> None:
        signal, reference = self._device.demods[0], self._device.demods[1]
        with self._device.set_transaction():
            reference.adcselect(TRIGGER_INPUT_1)
            self._device.extrefs[0].demodselect(1)
            self._device.extrefs[0].enable(1)

            signal.adcselect(INPUT_SELECT[settings.signal_input])
            signal.oscselect(0)
            signal.harmonic(1)
            signal.order(settings.filter_order)
            signal.timeconstant(settings.time_constant_s)
            signal.sinc(int(settings.sinc_filter))
            signal.rate(settings.sample_rate_hz)
            signal.enable(1)

            if settings.signal_input == "voltage":
                self._device.sigins[0].ac(int(settings.ac_coupling))
                self._device.sigins[0].diff(int(settings.differential))
                self._device.sigins[0].imp50(int(settings.impedance_50_ohm))

        # The device rounds these to what it supports: keep the actual values
        self.settings = replace(
            settings,
            time_constant_s=float(signal.timeconstant()),
            sample_rate_hz=float(signal.rate()),
        )
        _wait_for(
            lambda: bool(self._device.extrefs[0].locked()),
            "Reference not locked: check the chopper and the cable to Trigger Input 1",
        )
        self._set_range(settings.input_range)

    def read(self, average_time_s: float, *, settle: bool = False) -> Reading:
        server = self._session.daq_server
        wanted = max(1, round(average_time_s * self.settings.sample_rate_hz))
        chunks: list[dict[str, np.ndarray]] = []
        server.subscribe(self._sample_path)
        try:
            if settle:
                time.sleep(self.settings.settling_time_s)
            server.sync()  # drop samples from before this point
            deadline = time.monotonic() + average_time_s + 2.0
            while (missing := wanted - sum(len(c["x"]) for c in chunks)) > 0:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.device_id} is {missing} of {wanted} samples short")
                data = server.poll(missing / self.settings.sample_rate_hz, 100, 0, True)
                if self._sample_path in data:
                    chunks.append(data[self._sample_path])
        finally:
            server.unsubscribe(self._sample_path)
        x, y, frequency = (
            np.concatenate([c[key] for c in chunks]) for key in ("x", "y", "frequency")
        )
        return average_samples(x, y, frequency, overload=self._overloaded())

    def describe(self) -> dict[str, Any]:
        return {"model": "MFLI", "id": self.device_id, "simulated": False}

    def close(self) -> None:
        """Stop using the device but leave it connected for the LabOne UI."""
        self._session.daq_server.disconnect()

    @property
    def _input(self) -> Any:
        voltage = self.settings.signal_input == "voltage"
        return self._device.sigins[0] if voltage else self._device.currins[0]

    def _set_range(self, input_range: float | None) -> None:
        if input_range is None:
            self._input.autorange(1)  # the device resets this to 0 when done
            _wait_for(lambda: not self._input.autorange(), "Auto-range did not finish")
        else:
            self._input.range(input_range)
        self.settings = replace(self.settings, input_range=float(self._input.range()))

    def _overloaded(self) -> bool:
        """The input extremes are normalized to the range, so 1 means clipping."""
        return max(abs(self._input.max()), abs(self._input.min())) >= 0.99


def _wait_for(condition: Callable[[], bool], message: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError(message)
        time.sleep(0.1)
