"""Manual scan with simulated instruments and a throwaway datman store."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import datman as dm
import numpy as np

from instruments.lockin import LockInSettings
from instruments.simulated import VirtualSetup, simulated_instruments
from manual_scan import ManualScan, ManualSettings, new_plot, resume_or_start
from plotting import STYLE
from storage import TABLE, read_table


class ManualScanTest(unittest.TestCase):
    def setUp(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.store = dm.Store(Path(tempdir.name), project="test", author="tester").init()
        self.stage, self.lockin, _ = simulated_instruments(VirtualSetup(time_scale=0.0))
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
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            entry = manual.finish()
        self.assertIn(entry.id, printed.getvalue())  # the id is shown when an entry is saved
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

    def test_rerunning_the_cell_continues_the_open_scan(self) -> None:
        manual = self.start()
        manual.read_point()
        settings = ManualSettings(sample="other")
        with contextlib.redirect_stdout(io.StringIO()):
            again = resume_or_start(manual, self.lockin, self.stage, settings)
            self.assertIs(again, manual)
            manual.finish()
            new = resume_or_start(manual, self.lockin, self.stage, settings)
        self.assertIsNot(new, manual)
        self.assertEqual(new.settings, settings)
        self.assertIsNot(resume_or_start(None, self.lockin, self.stage, settings), new)

    def test_attach_files_before_and_after_finish(self) -> None:
        files = tempfile.TemporaryDirectory()
        self.addCleanup(files.cleanup)
        folder = Path(files.name)
        (folder / "before.txt").write_text("in the run")
        (folder / "after.txt").write_text("next to the run")
        manual = self.start()
        manual.read_point()
        with contextlib.redirect_stdout(io.StringIO()):
            manual.attach(folder / "before.txt")
            entry = manual.finish()
            manual.attach(folder / "after.txt", notes="spectrum analyzer")
        self.assertIn("extra/before.txt", entry.files)
        (extra,) = self.store.find(tags="extra-files", hidden=True)
        self.assertEqual((extra.files, extra.meta["source"]), (("after.txt",), [entry.id]))
        self.assertEqual(extra.tags, ("extra-files", "fringes", "simulated"))  # not "manual-scan"
        self.assertIn(extra.id, self.store.get(entry.id).notes)

    def test_rejects_too_long_average_without_lockin(self) -> None:
        with self.assertRaises(ValueError):
            ManualSettings(sample="chip A/3", use_lockin=False, average_time_s=10)


class ManualPlotTest(unittest.TestCase):
    def test_title_fonts_and_minor_ticks(self) -> None:
        plot = new_plot(ManualSettings(sample="chip A/3"), "V", note=" (fake data)")
        for point in ((20, 1e-4), (22, 2e-4), (21, 1.5e-4)):
            plot.add(*point)
        plot.png()
        axes = plot.figure.axes[0]
        newest, previous = axes.lines[2], axes.lines[1]
        self.assertEqual((list(newest.get_xdata()), list(previous.get_xdata())), ([21], [22]))
        self.assertEqual(axes.get_title(), "chip A/3 manual scan (fake data)")
        self.assertEqual(axes.title.get_fontsize(), STYLE["axes.titlesize"])
        self.assertEqual(axes.xaxis.label.get_fontsize(), STYLE["axes.labelsize"])
        self.assertTrue(len(axes.xaxis.get_minorticklocs()) and len(axes.yaxis.get_minorticklocs()))


if __name__ == "__main__":
    unittest.main()
