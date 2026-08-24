# https://github.com/Quantum-Optics-LKB/Piezo/blob/main/Piezo/BPC.py

#TODO: get the maximum displacement of the device and verify the input values. 



import sys
import clr
import time

import traceback
import numpy as np

from typing import Any, Tuple


sys.path.append(r"C:\Program Files\Thorlabs\Kinesis")
clr.AddReference("System")
clr.AddReference("Thorlabs.MotionControl.Controls")
clr.AddReference("Thorlabs.MotionControl.DeviceManagerCLI")
clr.AddReference("Thorlabs.MotionControl.Benchtop.PiezoCLI")
clr.AddReference("Thorlabs.MotionControl.GenericPiezoCLI")
clr.AddReference("Thorlabs.MotionControl.GenericMotorCLI")

from System.Collections import *
from System import Decimal
import Thorlabs.MotionControl.Controls
from Thorlabs.MotionControl.Benchtop.Piezo import *
from Thorlabs.MotionControl.Benchtop.PiezoCLI import *
from Thorlabs.MotionControl.DeviceManagerCLI import *
from Thorlabs.MotionControl.GenericMotorCLI import *
from Thorlabs.MotionControl.GenericPiezoCLI import *



class BPCAxis:
    def __init__(self, channel):
        self.channel = channel
        self.pos = float(str(self.channel.GetPosition()))
        self.step = float(str(self.channel.GetJogSteps().PositionStepSize))
        self.channel.StartPolling(250)
        time.sleep(0.25)
        self.channel.EnableDevice()

    def move_to(self, pos: float) -> None:
        # pos = max(pos, float(str(self.channel.GetPositionMin())))
        pos = Decimal(pos)
        self.channel.SetPosition(Decimal(pos))
        self.pos = float(str(self.channel.GetPosition()))

    def increment(self, n: int = 1) -> None:
        self.move_to(self.pos + n * self.step)

    def decrement(self, n: int = 1) -> None:
        self.move_to(self.pos - n * self.step)

    def disconnect(self) -> None:
        self.channel.StopPolling()
        self.channel.DisableDevice()


class BPC:
    def __init__(self, serial: str = None):
        self.device_prefix = BenchtopPiezo.DevicePrefix
        self.serial = serial

        DeviceManagerCLI.BuildDeviceList()
        device_list = DeviceManagerCLI.GetDeviceList(self.device_prefix)
        if len(device_list) == 0:
            raise ConnectionError("No device found")
        
        if self.serial is None:
            msg = ["Serial number not specified. Please choose from the following list of devices found:"]
            msg += [f"[{i}] Dev {i}: {dev}" for i, dev in enumerate(device_list)]
            msg += ["Enter below: "] 
            msg = "\n".join(msg)
            choice = int(input(msg))
            self.serial = device_list[choice]
        if self.serial not in device_list:
            raise ConnectionError("Invalid device selected")

        self.connect()
        self.x = BPCAxis(self.device.GetChannel("1"))
        self.y = BPCAxis(self.device.GetChannel("2"))
        self.z = BPCAxis(self.device.GetChannel("3"))

        print("Motion control initialization successful!")
        print(f"Device name: {self.device_info.Name}")
        print(f"Serial Number: {self.device_info.SerialNumber}")
        print(f"Number of channels: {self.device.ChannelCount}")
        print(self.device_info.Description)
        print(f"Device position:"+"\n\t".join([f"x = {self.pos_x} um", f"y = {self.pos_y} um", f"z = {self.pos_z} um"]))

    def connect(self):
        try:
            Thorlabs.MotionControl.Benchtop.PiezoCLI.BenchtopPiezo.ConnectDevice
            self.device = BenchtopPiezo.CreateBenchtopPiezo(self.serial)
            self.device.Connect(self.serial)
            self.device_info = self.device.GetDeviceInfo()
            self.device.EnableCommsListener # ??
        except Exception:
            print("ERROR : Could not connect to the device")
            print(traceback.format_exc())

    def disconnect(self) -> None:
        self.x.disconnect()
        self.y.disconnect()
        self.z.disconnect()
        self.device.StopPolling()
        self.device.Disconnect(True)

    @property
    def pos(self) -> Tuple[float, float, float]:
        return self.x.pos, self.y.pos, self.z.pos

    def move_to(
            self, 
            x: None|float=None, 
            y: None|float=None,
            z: None|float=None
        ) -> None:
        if x is not None:
            self.x.move_to(x)
        if y is not None:
            self.y.move_to(y)
        if z is not None:
            self.z.move_to(z)