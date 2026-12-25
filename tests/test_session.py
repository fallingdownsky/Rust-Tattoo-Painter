"""Session with a fake screen: settings, plan, and startup. No real mouse or windows."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from src.config import Config, ConfigError, load_config
from src.core.calibration import palette_cells
from src.core.palette import DEFAULT_COLORS
from src.core.paths import Brush
from src.core.planner import SKIN, Placement, Rect, Timings
from src.session import Session


class FakeScreen:
    def __init__(self):
        self.point = (700, 700)
        self.presses = 0
        self.title = "Rust"
        self.under_cursor = "Rust"

    def move_to(self, x, y):
        self.point = (x, y)

    def button_down(self):
        self.presses += 1

    def button_up(self):
        pass

    def position(self):
        return self.point

    def key_is_down(self, key):
        return False

    def foreground(self):
        return 1, self.title

    def window_at(self, x, y):
        return self.under_cursor

    def find_window(self, title):
        return 1

    def client_area(self, window):
        return Rect(0, 0, 1000, 1000)

    def focus(self, window):
        self.title = "Rust"
        return True

    def grab(self, area):
        return Image.new("RGB", (area.width, area.height), SKIN)


class FakeGame(FakeScreen):
    """Paint with a hard brush whose width follows the slider, as in the trainer."""

    def __init__(self):
        super().__init__()
        self.pixels = np.full((1000, 1000, 3), SKIN, dtype=np.uint8)
        self.cells = palette_cells((400, 100), (460, 240))
        self.width, self.color, self.held = 12, DEFAULT_COLORS[0], False

    def button_down(self):
        super().button_down()
        x, y = self.point
        if self.point in self.cells:
            self.color = DEFAULT_COLORS[self.cells.index(self.point)]
        elif y == 300 and 400 <= x <= 500:
            self.width = round(2 + 38 * (x - 400) / 100)
        else:
            self.held = True
            self.dab(x, y)

    def button_up(self):
        self.held = False

    def move_to(self, x, y):
        if self.held:
            count = max(abs(x - self.point[0]), abs(y - self.point[1])) + 1
            for dab_x, dab_y in zip(
                np.linspace(self.point[0], x, count), np.linspace(self.point[1], y, count)
            ):
                self.dab(round(dab_x), round(dab_y))
        super().move_to(x, y)

    def dab(self, x, y):
        left, top = x - self.width // 2, y - self.width // 2
        self.pixels[top:top + self.width, left:left + self.width] = self.color

    def grab(self, area):
        part = self.pixels[area.top:area.bottom, area.left:area.right]
        return Image.fromarray(part.copy())


def calibrated_config():
    return Config(
        palette_first=(400, 100), palette_last=(460, 240),
        canvas=Rect(100, 100, 300, 300),
        slider_start=(400, 300), slider_end=(500, 300), brushes=[Brush.hard(10)],
        timings=Timings(1, 1, 0, 0, 0, 100_000),
        dry_run=False,
    )


class FakeOverlay:
    """Return a placement immediately, as if Enter or Esc were pressed."""

    result = None

    def __init__(self, *args, opacity, **kwargs):
        self.opacity = opacity

    def run(self):
        return self.result

    def close(self):
        pass


class SessionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "config.json"
        self.picture = Path(folder.name) / "black.png"
        Image.new("RGB", (20, 20), "black").save(self.picture)
        self.use(FakeScreen())

    def use(self, screen):
        self.screen = screen
        self.session = Session(calibrated_config(), self.path, screen)
        self.session.countdown_s = 0
        for name, value in (("grab_screen", screen.grab), ("_SETTLE_S", 0)):
            replacement = patch(f"src.session.{name}", value)
            replacement.start()
            self.addCleanup(replacement.stop)

    def load(self, measured=True):
        self.session.load(str(self.picture))
        self.session.placed = True
        self.session._measured = measured
        self.session.rebuild_plan()

    def place(self, placement):
        with (
            patch("src.session.PlacementOverlay", FakeOverlay),
            patch.object(FakeOverlay, "result", placement),
        ):
            self.assertTrue(self.session.open_overlay())
            self.wait()

    def wait(self):
        self.session._thread.join(20)
        self.assertIsNone(self.session.job)

    def test_plan_is_ready_after_loading(self):
        self.load()
        self.assertTrue(self.session.plan.strokes)
        self.assertTrue(self.session.plan_png.startswith(b"\x89PNG"))
        self.assertTrue(self.session.original_png.startswith(b"\x89PNG"))

    def test_bad_file_is_reported_not_raised(self):
        self.path.write_text("not an image", encoding="utf-8")
        self.session.load(str(self.path))
        self.assertIsNone(self.session.image)

    def test_update_saves_and_drops_old_plan(self):
        self.load()
        self.session.update(white_threshold=230)
        self.assertIsNone(self.session.plan)
        self.assertEqual(load_config(self.path).white_threshold, 230)

    def test_uneven_background_is_not_painted(self):
        shade = np.tile(np.linspace(180, 235, 200), (200, 1))
        pixels = np.dstack([shade] * 3).astype(np.uint8)
        pixels[70:130, 70:130] = 20
        Image.fromarray(pixels).save(self.picture)
        self.load()
        self.assertFalse(self.session.background_left)
        self.assertEqual({stroke.color for stroke in self.session.plan.strokes}, {0})
        self.session.update(background_tolerance=0)
        self.session.rebuild_plan()
        self.assertGreater(self.session.plan.color_count, 1)

    def test_delays_do_not_drop_plan(self):
        self.load()
        self.session.update(timings=Timings())
        self.assertIsNotNone(self.session.plan)

    def test_brush_is_found_and_picture_is_painted_without_user(self):
        game = FakeGame()
        self.use(game)
        self.load(measured=False)
        self.session.start_painting()
        self.wait()
        sizes = [brush.px for brush in self.session.config.brushes]
        self.assertEqual(sizes, [2, 4, 7, 13, 25, 40])
        self.assertEqual(load_config(self.path).brushes, self.session.config.brushes)
        self.assertGreater(self.session.plan.size_count, 1)

        black = (game.pixels == DEFAULT_COLORS[0]).all(axis=2)
        self.assertGreater(black[100:300, 100:300].mean(), 0.99)
        black[98:302, 98:302] = False
        self.assertFalse(black.any())
        self.assertLess(game.presses, 40)

        # Do not measure the brush again until the image is placed again.
        before = game.presses
        self.session.start_painting()
        self.wait()
        plan = self.session.plan
        self.assertEqual(game.presses - before, len(plan.strokes) + plan.size_count + 1)

    def test_invisible_brush_stops_painting(self):
        self.load(measured=False)
        self.session.start_painting()
        self.wait()
        self.assertFalse(self.session._measured)
        # Test strokes only: at most six, each with additional size and color clicks.
        self.assertLessEqual(self.screen.presses, 18)

    def test_dry_run_does_not_measure_brush(self):
        self.load(measured=False)
        self.session.update(dry_run=True)
        self.session.start_painting()
        self.wait()
        self.assertEqual(self.screen.presses, 0)

    def test_new_brush_does_not_recalculate_colors(self):
        self.load()
        with patch("src.session.map_colors") as map_colors:
            self.session.update(brushes=[Brush.hard(5), Brush.hard(20)])
            self.session.rebuild_plan()
            map_colors.assert_not_called()
        self.assertTrue(self.session.plan.strokes)

    def test_switching_dry_run_starts_from_first_stroke(self):
        self.load()
        self.session.done = 5
        self.session.update(dry_run=True)
        self.assertEqual(self.session.done, 0)

    def test_dry_run_never_presses(self):
        self.load()
        self.session.update(dry_run=True)
        self.assertTrue(self.session.start_painting())
        self.wait()
        self.assertEqual(self.screen.presses, 0)

    def test_painting_continues_from_saved_stroke(self):
        image = Image.new("RGB", (200, 200), "white")
        for x, y in ((10, 10), (110, 10), (10, 110), (110, 110)):
            ImageDraw.Draw(image).rectangle((x, y, x + 74, y + 74), fill="black")
        image.save(self.picture)
        self.load()
        self.assertGreaterEqual(len(self.session.plan.strokes), 4)
        self.session.done = 2
        self.session.start_painting()
        self.wait()
        # Two extra clicks: the Size slider and color selection.
        self.assertEqual(self.screen.presses, len(self.session.plan.strokes) - 2 + 2)
        self.assertEqual(self.session.done, 0)

    def test_no_painting_without_calibration(self):
        self.load()
        self.session.config.slider_start = None
        self.session.start_painting()
        self.wait()
        self.assertEqual(self.screen.presses, 0)

    def test_points_count_while_game_is_not_active(self):
        self.screen.title = "Rust Tattoo Painter"
        self.session.calibrate_slider()
        self.session._points.put((410, 320))
        self.session._points.put((510, 320))
        self.wait()
        self.assertEqual(self.session.config.slider_start, (410, 320))
        self.assertEqual(self.session.config.brushes, [])  # old sizes are no longer valid

    def test_points_over_other_window_are_ignored(self):
        before = self.session.config.slider_start
        self.screen.under_cursor = "Rust Tattoo Painter"
        self.session.calibrate_slider()
        self.session._points.put((410, 320))
        self.session._points.put((510, 320))
        self.session._points.put(None)
        self.wait()
        self.assertEqual(self.session.config.slider_start, before)

    def test_only_one_job_at_a_time(self):
        self.session.calibrate_slider()
        self.assertFalse(self.session.start_painting())
        self.session.cancel()
        self.wait()

    def test_enter_sets_place_and_keeps_rotation(self):
        """Regression: canvas calibration used to refit the image and lose its rotation."""
        wide = Path(self.picture).with_name("wide.png")
        Image.new("RGB", (40, 20), "black").save(wide)
        self.session.load(str(wide))
        self.assertFalse(self.session.placed)
        self.place(Placement(200, 400, 120, 60, 90))
        self.assertTrue(self.session.placed)
        self.assertEqual(self.session.placement.angle, 90)
        canvas = self.session.config.canvas
        self.assertAlmostEqual(canvas.width, 64, delta=2)
        self.assertAlmostEqual(canvas.height, 124, delta=2)
        self.session.rebuild_plan()
        xs, ys = zip(*(point for s in self.session.plan.strokes for point in s.points))
        self.assertGreater(max(ys) - min(ys), 1.5 * (max(xs) - min(xs)))

    def test_cancelled_overlay_keeps_old_place(self):
        self.load()
        self.place(Placement(200, 200, 100, 100))
        self.assertFalse(self.session._measured)  # the camera may have moved
        before = self.session.placement
        self.place(None)
        self.assertIs(self.session.placement, before)
        self.assertTrue(self.session.placed)

    def test_place_over_panel_is_not_accepted(self):
        self.session.load(str(self.picture))
        self.place(Placement(600, 500, 100, 100))
        self.assertFalse(self.session.placed)

    def test_no_painting_until_picture_is_placed(self):
        self.load()
        self.session.placed = False
        self.session.start_painting()
        self.wait()
        self.assertEqual(self.screen.presses, 0)

    def test_config_rejects_bad_opacity(self):
        self.path.write_text(json.dumps({"overlay_opacity": 2}), encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_config(self.path)


if __name__ == "__main__":
    unittest.main()
