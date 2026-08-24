from zhinst.toolkit import Session

class ZiDaq:
    def __init__(self, dev_id: str):
        self.dev_id = dev_id
        self.session = Session('localhost', 8004, self.dev_id)
        self.device = self.session.connect_device(self.dev_id)

        self.device.demods[0].enable(1)
        self.device.demods[0].rate(100)
        self.actual_rate = self.device.demods[0].rate()

        self.daq = self.session.module.daq
        self.daq.device(self.device)
        self.daq.type(0) # 0 = continuous, 1 = edge trigger
        self.daq.grid.mode(2) # 2 = exact mapping to a time grid
        





