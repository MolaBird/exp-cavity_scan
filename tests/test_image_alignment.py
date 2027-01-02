"""Alignment to a reference image: the match of the spots, the reference file, the search and the simulated camera."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image as Picture

import image_alignment
from image_alignment import (
    BOX_PX,
    REACH_PX,
    ImageMatch,
    ImageSettings,
    LineScan,
    Look,
    SimulatedCamera,
    align_to_image,
    blurred,
    coordinate,
    cut,
    find_spots,
    fine,
    from_thorcam_view,
    load_reference,
    pattern_match,
    placed,
    search,
    show_reference,
    side_by_side,
    spot_radius,
    take_reference,
    top_of,
    tops_of,
)
from instruments.camera import TRIGGER_ATTEMPTS, ThorCamera
from instruments.simulated import VirtualSetup, simulated_instruments
from instruments.stage import Position

QUICK = ImageSettings(frames=1)
TRAVEL = Position(20.0, 20.0, 20.0)


def quiet():  # noqa: ANN201
    return contextlib.redirect_stdout(io.StringIO())


def blob(shape: tuple[int, int], centre: tuple[float, float], radius: float, height: float = 100.0) -> np.ndarray:
    rows, columns = np.indices(shape)
    return height * np.exp(-((rows - centre[0]) ** 2 + (columns - centre[1]) ** 2) / (2 * radius**2))


class PatternTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.pattern = fine(blob((BOX_PX, BOX_PX), (120, 120), 25) * rng.uniform(0, 1, (BOX_PX, BOX_PX)))

    def test_the_same_pattern_matches_whatever_its_brightness_and_wherever_it_sits(self) -> None:
        self.assertAlmostEqual(pattern_match(self.pattern, self.pattern), 1.0)
        self.assertAlmostEqual(pattern_match(3 * self.pattern + 50, self.pattern), 1.0)
        moved = np.roll(self.pattern, (REACH_PX, -REACH_PX), axis=(0, 1))
        self.assertAlmostEqual(pattern_match(moved, self.pattern), 1.0)

    def test_beyond_the_reach_and_for_another_pattern_it_is_low(self) -> None:
        self.assertLess(pattern_match(np.roll(self.pattern, REACH_PX + 6, axis=0), self.pattern), 0.5)
        other = fine(blob((BOX_PX, BOX_PX), (120, 120), 25) * np.random.default_rng(1).uniform(0, 1, (BOX_PX, BOX_PX)))
        self.assertLess(pattern_match(other, self.pattern), 0.5)
        self.assertEqual(pattern_match(np.zeros_like(self.pattern), self.pattern), 0.0)

    def test_the_fine_pattern_has_neither_the_outline_nor_the_brightness_of_the_spot(self) -> None:
        smooth = blob((BOX_PX, BOX_PX), (120, 120), 40)
        self.assertLess(np.abs(fine(smooth)).max(), 0.1 * smooth.max())
        self.assertAlmostEqual(float(fine(smooth + 500).mean()), float(fine(smooth).mean()), places=6)

    def test_blur_smooths_and_keeps_the_brightness(self) -> None:
        image = np.random.default_rng(0).normal(100, 20, (60, 80))
        self.assertIs(blurred(image, 0), image)
        self.assertLess(blurred(image, 3).std(), 0.3 * image.std())
        self.assertAlmostEqual(blurred(image, 3).mean(), image.mean())


class SpotTest(unittest.TestCase):
    def test_finds_the_spots_from_the_top_down(self) -> None:
        image = 5 + blob((600, 400), (450.0, 210.0), 20) + blob((600, 400), (120.0, 190.0), 20, 60)
        spots = find_spots(image)
        self.assertEqual(len(spots), 2)
        for found, true in zip(spots, ((120.0, 190.0), (450.0, 210.0))):
            np.testing.assert_allclose(found, true, atol=1.0)

    def test_a_faint_blob_and_an_empty_image_are_no_spot(self) -> None:
        image = 5 + blob((600, 400), (450.0, 210.0), 20) + blob((600, 400), (120.0, 190.0), 20, 10)
        self.assertEqual(len(find_spots(image)), 1)
        self.assertEqual(find_spots(np.full((300, 300), 7.0)), [])

    def test_the_radius_tells_the_size_not_the_brightness(self) -> None:
        small, large = (blob((BOX_PX, BOX_PX), (120, 120), radius) for radius in (15, 30))
        self.assertAlmostEqual(spot_radius(large) / spot_radius(small), 1.8, delta=0.15)  # both smoothed by 8 pixels
        self.assertAlmostEqual(spot_radius(7 * small + 30), spot_radius(small), delta=0.1)
        self.assertEqual(spot_radius(np.zeros((BOX_PX, BOX_PX))), 0.0)

    def test_a_square_beyond_the_image_repeats_its_edge(self) -> None:
        image = np.arange(100.0).reshape(10, 10)
        np.testing.assert_array_equal(cut(image, (5, 5), 4), image[3:7, 3:7])
        corner = cut(image, (0, 0), 4)
        self.assertEqual(corner.shape, (4, 4))
        self.assertEqual(corner[0, 0], image[0, 0])
        self.assertEqual(corner[3, 3], image[1, 1])


class SimulatedTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "reference.png"
        self.setup = VirtualSetup(time_scale=0.0, position=VirtualSetup().optimum)
        self.stage, _, _ = simulated_instruments(self.setup)
        self.best = self.setup.optimum

    def move(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        """Away from the aligned position, in chip coordinates [um]."""
        self.stage.move_to(Position(self.best.x + z, self.best.y + x, self.best.z + y))

    def error(self) -> tuple[float, float, float]:
        """Of chip x, y, z [um]."""
        now = self.stage.position
        return abs(now.y - self.best.y), abs(now.z - self.best.z), abs(now.x - self.best.x)

    def reference(self, **options: float) -> image_alignment.Reference:
        with quiet():
            return take_reference(self.stage, self.path, **options)

    def thorcam_view(self) -> Path:
        """A screenshot of the ThorCam window at the aligned position: turned, magnified, cropped, 8 bit."""
        camera = SimulatedCamera(self.stage)
        view = np.fliplr(np.rot90(np.mean([camera.snapshot() for _ in range(8)], axis=0), 1))
        picture = Picture.fromarray(np.uint8(np.clip(view / view.max(), 0, 1) * 255))
        picture = picture.resize((round(view.shape[1] * 1.0855), round(view.shape[0] * 1.0855)), Picture.BILINEAR)
        picture.crop((20, 10, 660, 330)).save(self.folder / "view.png")
        return self.folder / "view.png"


class ReferenceTest(SimulatedTest):
    def test_keeps_the_image_with_its_exposure_and_gain(self) -> None:
        with quiet() as printed:
            reference = take_reference(self.stage, self.path, exposure_ms=4.0, gain_db=6.0)
        self.assertIn("Reference of 320 x 640 pixels saved", printed.getvalue())
        self.assertEqual((reference.exposure_ms, reference.gain_db, reference.thorcam_view), (4.0, 6.0, False))
        with Picture.open(self.path) as picture:
            self.assertEqual(picture.mode, "I;16")
            self.assertEqual(picture.text["stage_um"], "12.100, 8.700, 11.500")
        again = load_reference(self.path)
        np.testing.assert_array_equal(again.image, reference.image)
        self.assertEqual(len(find_spots(again.image)), 2)

    def test_says_when_its_spots_are_saturated(self) -> None:
        with quiet() as printed:
            take_reference(self.stage, self.path, exposure_ms=200.0)
        self.assertIn("saturated: take it again with a shorter exposure_ms", printed.getvalue())

    def test_a_picture_of_the_thorcam_view_is_turned_back(self) -> None:
        frame = np.arange(12.0).reshape(3, 4)
        view = np.fliplr(np.rot90(frame, 1))  # rotated counter-clockwise, then flipped left-right
        np.testing.assert_array_equal(from_thorcam_view(view), frame)
        reference = load_reference(self.thorcam_view())
        self.assertTrue(reference.thorcam_view)
        self.assertIsNone(reference.exposure_ms)
        spots = find_spots(reference.image)
        self.assertEqual(len(spots), 2)
        self.assertGreater(spots[1][0] - spots[0][0], 400)  # one above the other, as in the camera image

    def test_the_view_is_compared_at_the_scale_of_the_camera(self) -> None:
        camera = SimulatedCamera(self.stage)
        matched = ImageMatch(camera, load_reference(self.thorcam_view()))
        seen = matched.look()
        self.assertGreater(seen.match, 0.9)
        self.assertGreater(seen.size, 0.9)

    def test_the_reference_must_show_the_same_beams(self) -> None:
        one_spot = image_alignment.Reference(self.reference().image[:320])
        with self.assertRaisesRegex(ValueError, "The reference shows 1 spots, the camera image 2"):
            ImageMatch(SimulatedCamera(self.stage), one_spot)
        dark = mock.MagicMock(max_value=1023)
        dark.snapshot.return_value = np.full((640, 320), 3.0)
        with self.assertRaisesRegex(ValueError, "shows no spot of light"):
            ImageMatch(dark, self.reference())

    def test_an_empty_or_missing_file_says_what_to_do(self) -> None:
        self.path.write_bytes(b"")
        for path, state in ((self.path, "empty"), (self.path.with_name("none.png"), "missing")):
            with self.assertRaisesRegex(FileNotFoundError, f"{state}: on an aligned waveguide device"):
                load_reference(path)

    def test_shows_the_reference_with_its_spots(self) -> None:
        with mock.patch("image_alignment.display") as display:
            show_reference(self.reference())
        (image,), _ = display.call_args
        self.assertTrue(bytes(image.data).startswith(b"\x89PNG"))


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

    def test_the_search_uses_the_exposure_of_the_reference_and_releases_it_after_an_error(self) -> None:
        reference, camera = self.reference(exposure_ms=4.0, gain_db=6.0), self.fake()
        camera.snapshot.side_effect = TimeoutError("No frame received from the camera")
        with mock.patch("image_alignment.ThorCamera", return_value=camera) as opened, self.assertRaises(TimeoutError):
            align_to_image(FakeStage(), reference, show=False)
        opened.assert_called_once_with(exposure_ms=4.0, gain_db=6.0)
        camera.close.assert_called_once()

    def test_the_settings_can_give_another_exposure(self) -> None:
        camera = self.fake()
        camera.snapshot.side_effect = TimeoutError("stop here")
        with mock.patch("image_alignment.ThorCamera", return_value=camera) as opened, self.assertRaises(TimeoutError):
            align_to_image(FakeStage(), load_reference(self.thorcam_view()), ImageSettings(exposure_ms=2.5), show=False)
        opened.assert_called_once_with(exposure_ms=2.5, gain_db=0.0)

    def test_a_camera_held_by_thorcam_says_so(self) -> None:
        with mock.patch("image_alignment.ThorCamera", side_effect=ConnectionError("found []")):
            with self.assertRaisesRegex(ConnectionError, "ThorCam must not hold it"):
                align_to_image(FakeStage(), self.reference(), show=False)

    def test_a_camera_given_is_left_open(self) -> None:
        camera = self.fake()
        align_to_image(self.stage, self.reference(), ImageSettings(frames=1, axes=("x",), steps_um=(0.5,)), camera=camera, show=False)
        camera.close.assert_not_called()

    def test_a_trigger_without_a_frame_is_repeated(self) -> None:
        frame = mock.MagicMock(image_buffer=np.ones((4, 4), np.uint16))
        camera = ThorCamera.__new__(ThorCamera)
        camera._camera = mock.MagicMock()
        camera._camera.get_pending_frame_or_null.side_effect = [None, frame]
        np.testing.assert_array_equal(camera.snapshot(), frame.image_buffer)
        self.assertEqual(camera._camera.issue_software_trigger.call_count, 2)
        camera._camera.get_pending_frame_or_null.side_effect = [None] * TRIGGER_ATTEMPTS
        with self.assertRaisesRegex(TimeoutError, "No frame received"):
            camera.snapshot()


class Landscape:
    """A match as the real one: a narrow peak, a ridge along y that leads beside it, and spots
    whose size tells the focus."""

    PEAK = Position(11.6, 9.5, 10.1)  # stage coordinates: chip z, x, y

    def __init__(self) -> None:
        self.seen: list[tuple[Position, int | None]] = []

    def __call__(self, position: Position, frames: int | None = None) -> Look:
        self.seen.append((position, frames))
        dz, dx, dy = (now - best for now, best in zip(position, self.PEAK))
        in_focus = float(np.exp(-((dz / 1.5) ** 2)))
        peak = 0.93 * np.exp(-((dx / 0.3) ** 2) - (dy / 0.4) ** 2)
        ridge = 0.7 * np.exp(-(((dx - 0.5) / 0.3) ** 2) - ((dy + 1.5) / 0.6) ** 2)  # the best wrong position
        return Look(float(in_focus * max(peak, ridge, 0.3)), float(np.exp(-abs(dz) / 4)))


class TwoSided(Landscape):
    """The beams focus above the chip: the spots have the size of the reference's at the peak and
    5 um above it, where the pattern is another and matches a little whatever x and y are."""

    def __call__(self, position: Position, frames: int | None = None) -> Look:
        seen = super().__call__(position, frames)
        dz = position.x - self.PEAK.x
        return Look(max(seen.match, 0.5 * float(np.exp(-((dz - 5) ** 2)))), 1 - abs(abs(dz - 2.5) - 2.5) / 8)


class SearchTest(unittest.TestCase):
    def run_search(self, start: Position, settings: ImageSettings = ImageSettings()) -> tuple[Position, list[LineScan], Landscape]:
        landscape, scans = Landscape(), []
        end = search(start, TRAVEL, settings, landscape, scans)
        return end, scans, landscape

    def test_finds_the_peak_and_sets_the_focus_by_the_size_first(self) -> None:
        end, scans, _ = self.run_search(Position(10.0, 10.0, 10.0))
        np.testing.assert_allclose(end, Landscape.PEAK, atol=0.03)
        self.assertEqual((scans[0].axis, scans[0].kind), ("z", "size"))
        self.assertAlmostEqual(scans[0].top, Landscape.PEAK.x, delta=0.25)
        self.assertFalse(any(scan.kind == "raster" for scan in scans))
        self.assertEqual({scan.step_um for scan in scans}, {0.5, 0.25, 0.2, 0.1})

    def test_a_grid_of_x_and_y_finds_the_peak_when_the_single_scans_end_beside_it(self) -> None:
        start = Position(11.0, 10.0, 8.6)  # on the ridge: the scan of x stays on it, the scan of y too
        end, scans, landscape = self.run_search(start)
        np.testing.assert_allclose(end, Landscape.PEAK, atol=0.03)
        rows = [scan for scan in scans if scan.kind == "raster"]
        self.assertEqual(len(rows), 13)  # y within 1.5 um, in steps of 0.25
        self.assertTrue(all(scan.axis == "x" and len(scan.matches) == 25 for scan in rows))  # x across the window
        self.assertTrue(all(frames == 1 for _, frames in landscape.seen[-1:0:-1] if frames is not None))

    def test_the_spots_have_the_size_of_the_reference_on_either_side_of_the_focus(self) -> None:
        z = np.arange(-3.0, 3.01, 0.5)
        sizes = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.92, 0.8, 0.7, 0.8, 0.93, 0.99, 0.91])
        better, other = tops_of(z, sizes, [0.3] * 11 + [0.5, 0.4])  # the one whose pattern matches better first
        self.assertAlmostEqual(better, 2.5, delta=0.1)
        self.assertAlmostEqual(other, -0.5, delta=0.1)
        self.assertEqual(tops_of(z, np.linspace(0.3, 0.8, 13), [0.3] * 13), [3.0])  # none as large: the nearest to it

    def test_when_one_side_of_the_focus_gives_no_good_match_the_other_is_tried(self) -> None:
        landscape, scans = TwoSided(), []
        start = Position(TwoSided.PEAK.x + 2.5, 10.0, 10.0)  # both sides within the window
        end = search(start, TRAVEL, ImageSettings(), landscape, scans)
        np.testing.assert_allclose(end, TwoSided.PEAK, atol=0.03)
        settled = [scan.top - TwoSided.PEAK.x for scan in scans if (scan.axis, scan.kind, scan.step_um) == ("z", "match", 0.5)]
        self.assertAlmostEqual(settled[0], 5.0, delta=0.3)  # first the side that looked better
        self.assertAlmostEqual(settled[1], 0.0, delta=0.3)
        self.assertFalse(any(scan.kind == "raster" for scan in scans))

    def test_stays_in_its_window_and_in_the_travel(self) -> None:
        start = Position(1.0, 19.0, 10.0)
        _, _, landscape = self.run_search(start, ImageSettings(window_um=4.0))
        for position, _ in landscape.seen:
            for value, first, limit in zip(position, start, TRAVEL):
                self.assertLessEqual(abs(value - first), 2.0 + 1e-9)
                self.assertTrue(0 <= value <= limit)

    def test_without_z_the_focus_is_left_alone(self) -> None:
        start = Position(11.5, 10.0, 10.0)
        end, scans, landscape = self.run_search(start, ImageSettings(axes=("x", "y")))
        self.assertTrue(all(position.x == start.x for position, _ in landscape.seen))
        self.assertEqual({scan.axis for scan in scans}, {"x", "y"})
        np.testing.assert_allclose((end.y, end.z), (Landscape.PEAK.y, Landscape.PEAK.z), atol=0.03)

    def test_the_top_lies_between_the_points(self) -> None:
        coordinates = np.arange(-1.0, 1.01, 0.25)
        self.assertAlmostEqual(top_of(coordinates, 1 - (coordinates - 0.1) ** 2), 0.1)
        self.assertEqual(top_of(coordinates, coordinates), 1.0)  # highest at the end: the end
        self.assertEqual(top_of(coordinates, np.where(coordinates == 0.25, 1.0, 0.0)), 0.25)

    def test_chip_axes_are_placed_on_the_stage(self) -> None:
        position = placed(Position(1.0, 2.0, 3.0), "x", 7.0)
        self.assertEqual(position, Position(1.0, 7.0, 3.0))
        self.assertEqual([coordinate(position, axis) for axis in "xyz"], [7.0, 3.0, 1.0])

    def test_settings_are_checked(self) -> None:
        for wrong in ({"axes": ()}, {"axes": ("a",)}, {"steps_um": ()}, {"window_um": 0}, {"frames": 0}, {"good_match": 1.5}):
            with self.assertRaises(ValueError):
                ImageSettings(**wrong)
        self.assertEqual(ImageSettings().step_um("z", 0.25), 0.5)


class AlignTest(SimulatedTest):
    def test_goes_back_to_where_the_reference_was_taken(self) -> None:
        reference = self.reference()
        self.move(x=1.3, y=-1.5, z=-2.1)  # the centre of the stage
        result = align_to_image(self.stage, reference, QUICK, show=False)
        self.assertTrue(result.found)
        self.assertGreater(result.final_match, 0.95)
        self.assertLess(result.initial_match, 0.6)
        x, y, z = self.error()
        self.assertLess(max(x, y), 0.05)
        self.assertLess(z, 0.3)
        self.assertEqual(result.position, self.stage.position)
        self.assertIn("Match with the reference: 0.", str(result))
        self.assertIn("at chip x, y, z = 8.", str(result))

    def test_a_screenshot_of_the_thorcam_view_serves_as_well(self) -> None:
        reference = load_reference(self.thorcam_view())
        self.move(x=-0.8, y=0.6, z=1.5)
        result = align_to_image(self.stage, reference, QUICK, show=False)
        self.assertTrue(result.found)
        x, y, z = self.error()
        self.assertLess(max(x, y), 0.05)
        self.assertLess(z, 0.3)

    def test_another_device_with_the_same_couplers_matches(self) -> None:
        reference = self.reference()
        other = VirtualSetup(time_scale=0.0, optimum=Position(9.2, 10.9, 9.4), rng=np.random.default_rng(5))
        stage, _, _ = simulated_instruments(other)
        result = align_to_image(stage, reference, QUICK, show=False)
        self.assertTrue(result.found)
        np.testing.assert_allclose(stage.position, other.optimum, atol=0.3)
        np.testing.assert_allclose(stage.position[1:], other.optimum[1:], atol=0.05)

    def test_without_a_matching_position_it_returns_to_the_start(self) -> None:
        reference = self.reference()
        self.move(x=1.0, y=0.5, z=1.0)
        start = self.stage.position
        result = align_to_image(self.stage, reference, ImageSettings(frames=1, good_match=1.0), show=False)
        self.assertFalse(result.found)
        self.assertEqual(self.stage.position, start)
        self.assertEqual(result.position, start)
        self.assertGreater(result.best_match, 0.9)
        self.assertLess(result.final_match, 0.7)
        self.assertRegex(str(result), r"No position matches the reference: the best match was (0\.9|1\.0)")
        self.assertIn("Back at the start", str(result))

    def test_tells_a_saturated_image(self) -> None:
        reference = self.reference()
        self.move(x=0.3)
        result = align_to_image(self.stage, reference, ImageSettings(frames=1, exposure_ms=200.0, axes=("x",)), show=False)
        self.assertTrue(result.saturated)
        self.assertIn("saturated at some positions: use a shorter exposure_ms", str(result))

    def test_the_stop_button_ends_it_at_the_best_position_so_far(self) -> None:
        reference = self.reference()
        self.move(x=1.0, y=0.5, z=0.5)
        camera = SimulatedCamera(self.stage)
        snapshot, taken = camera.snapshot, []

        def snapshot_then_stop() -> np.ndarray:
            taken.append(1)
            if len(taken) == 60:
                raise KeyboardInterrupt  # the stop button of the cell
            return snapshot()

        with mock.patch.object(camera, "snapshot", snapshot_then_stop):
            result = align_to_image(self.stage, reference, QUICK, camera=camera, show=False)
        self.assertTrue(result.stopped)
        self.assertIn("Stopped before the end", str(result))
        self.assertNotIn("Back at the start", str(result))
        self.assertNotEqual(self.stage.position, self.best)
        self.assertTrue(all(not np.isnan(scan.matches).any() for scan in result.scans[:-1]))
        self.assertTrue(np.isnan(result.scans[-1].matches).any())  # the scan under way

    def test_a_move_the_stage_does_not_finish_in_time_is_asked_again(self) -> None:
        reference = self.reference()
        self.move(x=0.3)
        move_to, moves = self.stage.move_to, []

        def slow_once(target: Position) -> None:
            moves.append(target)
            if len(moves) == 5:
                raise TimeoutError("Stage did not settle")
            move_to(target)

        settings = ImageSettings(frames=1, axes=("x",), steps_um=(0.25,))
        with mock.patch.object(self.stage, "move_to", slow_once):
            result = align_to_image(self.stage, reference, settings, show=False)
        self.assertEqual(moves[4], moves[5])
        self.assertTrue(result.found)
        self.assertLess(self.error()[0], 0.05)
        with mock.patch.object(self.stage, "move_to", side_effect=TimeoutError("Stage did not settle")):
            with self.assertRaises(TimeoutError):  # a stage that does not move at all still says so
                align_to_image(self.stage, reference, settings, show=False)

    def test_shows_the_spots_and_the_scans(self) -> None:
        reference, plots = self.reference(), []
        self.move(x=0.5, y=-0.4, z=0.5)

        class Kept(image_alignment.MatchPlot):
            def __init__(self, *arguments: object, **options: object) -> None:
                super().__init__(*arguments, **options)
                plots.append(self)

        with mock.patch("image_alignment.display"), mock.patch("plotting.display"), mock.patch("image_alignment.MatchPlot", Kept):
            result = align_to_image(self.stage, reference, QUICK)
        (plot,) = plots
        self.assertEqual(Picture.open(io.BytesIO(bytes(plot._images.value))).size, (2 * (2 * 320 + 36), 320))
        self.assertEqual([axes.get_xlabel() for axes in plot.axes], ["Chip z [µm]", "Chip x [µm]", "Chip y [µm]"])
        self.assertEqual(plot.axes[0].get_ylabel(), "Match with the reference")
        self.assertEqual(plot.figure.get_suptitle(), "Match along each scan (simulated)")
        for axis, axes in zip("zxy", plot.axes):
            mine = [scan for scan in result.scans if scan.axis == axis]
            self.assertEqual(len(axes.lines), len(mine) + 1)  # every scan, and where the stage went after the last
        self.assertTrue(plot.png().startswith(b"\x89PNG"))

    def test_the_images_show_every_spot_of_both(self) -> None:
        boxes = [np.random.default_rng(i).uniform(0, 100, (BOX_PX, BOX_PX)) for i in range(2)]
        for shown in (side_by_side(boxes, boxes), side_by_side(boxes, [])):
            self.assertEqual(Picture.open(io.BytesIO(shown)).size, (2 * (2 * 320 + 36), 320))


class SimulatedCameraTest(SimulatedTest):
    def test_the_spots_stay_while_the_pattern_changes_with_the_stage(self) -> None:
        camera = SimulatedCamera(self.stage)
        matched = ImageMatch(camera, self.reference())
        self.assertGreater(matched.look().match, 0.97)
        for x, y in ((0.5, 0.0), (0.0, 0.5), (1.5, -1.0)):
            self.move(x=x, y=y)
            for found, first in zip(find_spots(camera.snapshot().astype(float)), matched.spots):
                np.testing.assert_allclose(found, first, atol=8)
            self.assertLess(matched.look().match, 0.8)

    def test_away_from_the_focus_the_pattern_fades_and_below_it_the_spots_grow(self) -> None:
        matched = ImageMatch(SimulatedCamera(self.stage), self.reference())
        looks = []
        for z in (0.0, -1.0, -2.0, -3.0):
            self.move(z=z)
            looks.append(matched.look())
        self.assertEqual(sorted(looks, key=lambda look: -look.match), looks)
        self.assertEqual(sorted(looks, key=lambda look: -look.size), looks)
        self.assertLess(looks[-1].size, 0.85)
        self.move(z=2.0)
        self.assertLess(matched.look().match, 0.7)

    def test_exposure_and_gain_brighten_the_image(self) -> None:
        around_a_beam = (slice(70, 170), slice(110, 210))
        dim, bright = (
            SimulatedCamera(self.stage, exposure_ms=ms, gain_db=db).snapshot()[around_a_beam].astype(float).sum()
            for ms, db in ((2.0, 0.0), (4.0, 6.0))
        )
        self.assertAlmostEqual(bright / dim, 4.0, delta=0.2)
        self.assertEqual(SimulatedCamera(self.stage).describe()["simulated"], True)


if __name__ == "__main__":
    unittest.main()
