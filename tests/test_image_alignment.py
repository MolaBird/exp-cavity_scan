"""Alignment to a reference image: the match, the reference file, and simulated walks."""

import contextlib
import io
import signal
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image as Picture

import image_alignment
from image_alignment import (
    ImageMatch,
    SimulatedCamera,
    align_to_image,
    blurred,
    checked,
    load_reference,
    match,
    show_reference,
    side_by_side,
    take_reference,
)
from instruments.simulated import VirtualSetup, simulated_instruments
from instruments.stage import Position

INPUT_COUPLER = (60, 120, 130, 120)  # left, top, width, height: around the beam of the simulated camera


def quiet():  # noqa: ANN201
    return contextlib.redirect_stdout(io.StringIO())


class MatchTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.image = blurred(rng.normal(100, 20, (60, 80)), 2)

    def test_the_same_image_matches_whatever_its_brightness_and_contrast(self) -> None:
        self.assertAlmostEqual(match(self.image, self.image), 1.0)
        self.assertAlmostEqual(match(3 * self.image + 50, self.image), 1.0)

    def test_a_shifted_image_matches_less_and_an_unrelated_one_not(self) -> None:
        one, three = (match(np.roll(self.image, shift, axis=1), self.image) for shift in (1, 3))
        self.assertGreater(1.0, one)
        self.assertGreater(one, three)
        other = np.random.default_rng(1).normal(100, 20, self.image.shape)
        self.assertLess(abs(match(other, self.image)), 0.1)
        self.assertEqual(match(np.full(self.image.shape, 7.0), self.image), 0.0)

    def test_only_the_roi_is_compared(self) -> None:
        changed = self.image.copy()
        changed[:, 40:] = 0
        self.assertAlmostEqual(match(changed, self.image, roi=(0, 0, 40, 60)), 1.0)
        self.assertLess(match(changed, self.image), 0.9)
        for roi in ((-1, 0, 10, 10), (0, 0, 81, 10), (0, 50, 10, 11), (0, 0, 1, 10)):
            with self.assertRaises(ValueError):
                checked(roi, self.image.shape)

    def test_blur_smooths_and_keeps_the_brightness(self) -> None:
        smooth = blurred(self.image, 4)
        self.assertAlmostEqual(smooth.mean(), self.image.mean())
        self.assertLess(smooth.std(), 0.6 * self.image.std())
        self.assertIs(blurred(self.image, 0), self.image)


class SimulatedTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "reference.png"
        self.setup = VirtualSetup(time_scale=0.0, position=VirtualSetup().optimum)
        self.stage, _, _ = simulated_instruments(self.setup)
        self.best = self.setup.optimum

    def move(self, z: float = 0.0, x: float = 0.0, y: float = 0.0) -> None:
        """Away from the aligned position, in chip coordinates [um]."""
        self.stage.move_to(Position(self.best.x + z, self.best.y + x, self.best.z + y))

    def error(self) -> tuple[float, float, float]:
        """Of chip x, y, z [um]."""
        now = self.stage.position
        return abs(now.y - self.best.y), abs(now.z - self.best.z), abs(now.x - self.best.x)

    def reference(self, **options: float) -> image_alignment.Reference:
        with quiet():
            return take_reference(self.stage, self.path, **options)


class ReferenceTest(SimulatedTest):
    def test_keeps_the_image_with_its_exposure_and_gain(self) -> None:
        with quiet() as printed:
            taken = take_reference(self.stage, self.path, exposure_ms=4.0, gain_db=6.0)
        self.assertIn("480 x 360 pixels", printed.getvalue())
        self.assertNotIn("saturated", printed.getvalue())
        loaded = load_reference(self.path)
        np.testing.assert_array_equal(loaded.image, taken.image)
        self.assertEqual((loaded.exposure_ms, loaded.gain_db), (4.0, 6.0))
        self.assertGreater(match(loaded.image, SimulatedCamera(self.stage).snapshot()), 0.95)
        with Picture.open(self.path) as picture:
            self.assertEqual((picture.mode, picture.text["stage_um"]), ("I;16", "12.100, 8.700, 11.500"))

    def test_says_when_it_is_saturated(self) -> None:
        with quiet() as printed:
            take_reference(self.stage, self.path, exposure_ms=200.0)
        self.assertIn("saturated", printed.getvalue())

    def test_reads_an_image_saved_by_thorcam(self) -> None:
        gray = np.uint8(np.clip(SimulatedCamera(self.stage).snapshot() / 4, 0, 255))
        Picture.fromarray(np.dstack([gray] * 3)).save(self.path)  # 8 bits, three colors
        loaded = load_reference(self.path)
        self.assertEqual(loaded.image.shape, (360, 480))
        self.assertIsNone(loaded.exposure_ms)
        self.assertGreater(match(loaded.image, self.reference().image), 0.95)

    def test_an_empty_or_missing_file_says_what_to_do(self) -> None:
        for make, word in ((self.path.touch, "empty"), (self.path.unlink, "missing")):
            make()
            with self.assertRaisesRegex(FileNotFoundError, f"{word}.*take_reference"):
                load_reference(self.path)

    def test_shows_the_reference_with_the_roi(self) -> None:
        self.reference()
        with mock.patch("image_alignment.display") as display:
            show_reference(self.path, roi=INPUT_COUPLER)
        self.assertTrue(display.call_args.args[0].data.startswith(b"\x89PNG"))
        with self.assertRaises(ValueError), mock.patch("image_alignment.display"):
            show_reference(self.path, roi=(400, 0, 200, 100))


class FakeStage:
    position = Position(9.0, 9.5, 8.0)

    def describe(self) -> dict:
        return {"simulated": False}


class CameraTest(SimulatedTest):
    """The Thorlabs camera is opened for a call and released after it."""

    def fake(self) -> mock.MagicMock:
        camera = mock.MagicMock(max_value=1023)
        camera.snapshot.side_effect = lambda: SimulatedCamera(self.stage).snapshot()
        return camera

    def test_the_reference_opens_and_releases_it(self) -> None:
        camera = self.fake()
        with mock.patch("image_alignment.ThorCamera", return_value=camera) as opened, quiet():
            take_reference(FakeStage(), self.path, exposure_ms=4.0, gain_db=6.0)
        opened.assert_called_once_with(exposure_ms=4.0, gain_db=6.0)
        camera.close.assert_called_once()

    def test_the_walk_uses_the_exposure_of_the_reference_and_releases_it_after_an_error(self) -> None:
        reference, camera = self.reference(exposure_ms=4.0, gain_db=6.0), self.fake()
        camera.snapshot.side_effect = TimeoutError("No frame received from the camera")
        with mock.patch("image_alignment.ThorCamera", return_value=camera) as opened, self.assertRaises(TimeoutError):
            align_to_image(FakeStage(), reference, show=False)
        opened.assert_called_once_with(exposure_ms=4.0, gain_db=6.0)
        camera.close.assert_called_once()

    def test_a_camera_held_by_thorcam_says_so(self) -> None:
        with mock.patch("image_alignment.ThorCamera", side_effect=ConnectionError("found []")):
            with self.assertRaisesRegex(ConnectionError, "ThorCam must not hold it"):
                align_to_image(FakeStage(), self.reference(), show=False)

    def test_a_camera_given_is_left_open(self) -> None:
        camera = self.fake()
        align_to_image(self.stage, self.reference(), camera=camera, blur_px=(0.0,), show=False)
        camera.close.assert_not_called()


class WalkTest(SimulatedTest):
    def test_walks_back_to_where_the_reference_was_taken(self) -> None:
        reference = self.reference()
        for start in ((1.5, 1.3, -0.9), (-2.0, 2.0, 1.2), (0.5, -2.4, 2.2)):
            self.move(*start)
            result = align_to_image(self.stage, reference, show=False)
            x, y, z = self.error()
            self.assertLess(max(x, y), 0.15, start)
            self.assertLess(z, 0.7, start)
            self.assertGreater(result.final_match, max(0.98, result.initial_match))
            self.assertEqual(result.position, self.stage.position)
            self.assertEqual(len(result.walks), 2)
            self.assertFalse(result.saturated)
        self.assertRegex(str(result), r"Match with the reference: 0\.\d+ -> 0\.99\d at chip x, y, z = .* um \(\d+ points\)")

    def test_a_cavity_without_light_at_its_output_aligns_to_a_waveguide(self) -> None:
        reference = self.reference()
        self.move(1.0, -1.6, 1.4)
        result = align_to_image(self.stage, reference, camera=SimulatedCamera(self.stage, transmits=False), show=False)
        x, y, _ = self.error()
        self.assertLess(max(x, y), 0.15)
        # the images differ at the output coupler, so a waveguide would match better here
        self.assertLess(result.final_match, match(SimulatedCamera(self.stage).snapshot(), reference.image))

    def test_compares_only_the_roi(self) -> None:
        reference = self.reference()
        self.move(0.0, 1.8, -1.2)
        result = align_to_image(self.stage, reference, roi=INPUT_COUPLER, camera=SimulatedCamera(self.stage, transmits=False), show=False)
        self.assertLess(max(self.error()[:2]), 0.15)
        self.assertGreater(result.final_match, 0.98)
        with self.assertRaises(ValueError):
            align_to_image(self.stage, reference, roi=(400, 0, 200, 100), show=False)

    def test_refuses_a_reference_of_another_size(self) -> None:
        wrong = image_alignment.Reference(np.zeros((100, 100)))
        with self.assertRaisesRegex(ValueError, "480 x 360 pixels, the reference 100 x 100"):
            align_to_image(self.stage, wrong, show=False)

    def test_tells_a_saturated_image(self) -> None:
        reference = self.reference()
        self.move(0.0, 0.5, 0.5)
        result = align_to_image(self.stage, reference, exposure_ms=200.0, blur_px=(0.0,), show=False)
        self.assertTrue(result.saturated)
        self.assertIn("saturated", str(result))

    def test_far_from_the_device_it_stays_in_its_window(self) -> None:
        reference = self.reference()
        self.move(0.0, 9.0, 0.0)
        start = self.stage.position
        result = align_to_image(self.stage, reference, blur_px=(0.0,), show=False)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(self.stage.position, start)), 3.0 + 1e-9)
        self.assertLess(result.final_match, 0.9)

    def test_an_interrupt_ends_it_after_the_walk_under_way(self) -> None:
        reference = self.reference()
        self.move(1.0, 1.5, -1.0)
        camera, handler = SimulatedCamera(self.stage), signal.getsignal(signal.SIGINT)
        snapshot, taken = camera.snapshot, []

        def snapshot_then_stop() -> np.ndarray:
            taken.append(1)
            if len(taken) == 40:
                signal.raise_signal(signal.SIGINT)  # the stop button of the cell
            return snapshot()

        with mock.patch.object(camera, "snapshot", snapshot_then_stop), quiet() as printed:
            result = align_to_image(self.stage, reference, camera=camera, show=False)
        self.assertIn("Alignment interrupted", printed.getvalue())
        self.assertEqual(len(result.walks), 1)
        self.assertIs(signal.getsignal(signal.SIGINT), handler)

    def test_shows_both_images_and_the_walk(self) -> None:
        reference, plots = self.reference(), []
        self.move(0.5, 1.0, -0.8)

        class Kept(image_alignment.MatchPlot):
            def __init__(self, *arguments: object) -> None:
                super().__init__(*arguments)
                plots.append(self)

        with mock.patch("image_alignment.display"), mock.patch("plotting.display"), mock.patch("image_alignment.MatchPlot", Kept):
            result = align_to_image(self.stage, reference, roi=INPUT_COUPLER)
        (plot,) = plots
        self.assertEqual(Picture.open(io.BytesIO(bytes(plot._frames.value))).size, (1000, 368))
        self.assertEqual(len(plot.points), sum(len(walk.history) for walk in result.walks))
        self.assertEqual(sum(line.get_linestyle() == "--" for line in plot.axes[0].lines), 2)  # where each walk starts
        self.assertEqual(plot.axes[0].get_ylabel(), "Match with the reference")
        self.assertTrue(plot.png().startswith(b"\x89PNG"))


class SimulatedCameraTest(SimulatedTest):
    def test_the_chip_moves_with_the_stage_and_blurs_out_of_focus(self) -> None:
        camera, reference = SimulatedCamera(self.stage), self.reference().image
        sharp = camera.snapshot().astype(float)
        matches = []
        for x in (0.0, 0.5, 1.0, 2.0):
            self.move(x=x)
            matches.append(match(camera.snapshot(), reference))
        self.assertEqual(matches, sorted(matches, reverse=True))
        self.move(z=4.0)
        blurry = camera.snapshot().astype(float)
        steepest = [np.abs(np.diff(image[160:200, 90:150], axis=1)).max() for image in (blurry, sharp)]  # the input coupler
        self.assertLess(steepest[0], 0.6 * steepest[1])

    def test_the_match_reading_stands_in_for_the_lock_in(self) -> None:
        matched = ImageMatch(SimulatedCamera(self.stage), self.reference().image)
        reading = matched.read(0.3, settle=True)
        self.assertGreater(reading.r, 0.95)
        self.assertFalse(reading.overload)
        self.assertEqual(matched.frame.shape, (360, 480))
        self.assertTrue(side_by_side(matched.reference, matched.frame, None).startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
