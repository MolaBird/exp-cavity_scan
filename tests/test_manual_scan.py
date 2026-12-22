"""Manual scan with simulated instruments and a throwaway datman store."""

import tempfile
import unittest
from pathlib import Path

import datman as dm
import numpy as np

from instruments.lockin import LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from manual_scan import ManualScan, ManualSettings, fake_points, scan_figure
from plotting import STYLE
from storage import TABLE, read_table


class ManualScanTest(unittest.TestCase):
    def setUp(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.store = dm.Store(Path(tempdir.name), project="test", author="tester").init()
        self.stage, self.lockin, *_ = simulated_instruments(VirtualSetup(time_scale=0.0))
        self.lockin.configure(LockInSettings())

    def start(self, **changes: object) -> ManualScan:
        settings = ManualSettings(sample="chip A/3", tags="fringes", notes="by hand", **changes)
        return ManualScan(self.lockin, self.stage, settings, store=self.store, show=False)

    def test_points_are_sealed_as_one_entry(self) -> None:
        manual = self.start()
        manual._read_button.click()
        manual.read_point()
        manual.read_point()
        self.assertTrue(manual._status.value.startswith("1 points. Last: 20.000 mA"))
        (draft,) = self.store.drafts()  # every point is on disk before Finish
        self.assertEqual(draft.meta["points"], 3)
        entry = manual.finish()
        self.assertIs(manual.finish(), entry)  # a second call changes nothing
        table = read_table(entry)
        np.testing.assert_allclose(table["current_ma"], [20, 20.5, 21])
        self.assertEqual(entry.name, "chip A/3 manual scan")
        self.assertEqual(entry.tags, ("fringes", "manual-scan", "simulated"))
        self.assertEqual((entry.priority, entry.notes), (-1, "by hand"))
        self.assertEqual(entry.meta["scan"]["readout"], "lock-in")
        self.assertIsNotNone(entry.preview)
        self.assertEqual(entry.verify(), [])
        with self.assertRaises(RuntimeError):
            manual.read_point()

    def test_finish_without_points_saves_nothing(self) -> None:
        self.assertIsNone(self.start().finish())
        self.assertEqual((self.store.drafts(), self.store.find(hidden=True)), ([], []))

    def test_voltage_readout(self) -> None:
        manual = self.start(use_lockin=False, name="direct, no lock-in")
        manual.read_point()
        entry = manual.finish()
        self.assertEqual(entry.name, "direct, no lock-in")
        self.assertIn("voltage_v", read_table(entry).dtype.names)
        self.assertEqual(entry.meta["signal_unit"], "V")

    def test_unfinished_points_stay_in_a_draft(self) -> None:
        manual = self.start()
        manual.read_point()
        manual.read_point()
        (draft,) = self.store.drafts()  # what `datman drafts` shows after the kernel died
        rows = np.genfromtxt(draft.path(TABLE), delimiter=",", names=True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(draft.seal().verify(), [])

    def test_rejects_too_long_average_without_lockin(self) -> None:
        with self.assertRaises(ValueError):
            ManualSettings(sample="chip A/3", use_lockin=False, average_time_s=10)


class ManualPlotTest(unittest.TestCase):
    def test_title_fonts_and_minor_ticks(self) -> None:
        settings = ManualSettings(sample="chip A/3")
        figure = scan_figure(fake_points(settings, 50), settings, "V", note=" (fake data)")
        axes = figure.axes[0]
        self.assertEqual(axes.get_title(), "chip A/3 manual scan (fake data)")
        self.assertEqual(axes.title.get_fontsize(), STYLE["axes.titlesize"])
        self.assertEqual(axes.xaxis.label.get_fontsize(), STYLE["axes.labelsize"])
        self.assertTrue(len(axes.xaxis.get_minorticklocs()) and len(axes.yaxis.get_minorticklocs()))


if __name__ == "__main__":
    unittest.main()
