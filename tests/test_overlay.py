"""Overlay calculations: movement, scaling, rotation, and pixels. Not the window itself."""

import math
import unittest

import numpy as np
from PIL import Image

from src.core.palette import DEFAULT_COLORS, Palette
from src.core.planner import Placement, PlanSettings, Rect
from src.overlay import render, transform


class TransformTest(unittest.TestCase):
    def setUp(self):
        self.placement = Placement(100, 100, 80, 40)

    def test_fit_centers_and_keeps_proportions(self):
        placement = transform.fit((200, 100), Rect(100, 100, 500, 500), share=0.5)
        self.assertEqual((placement.center_x, placement.center_y), (300, 300))
        self.assertEqual((placement.width, placement.height), (200, 100))

    def test_move_keeps_size(self):
        self.assertEqual(transform.move(self.placement, 5, -7), Placement(105, 93, 80, 40))

    def test_zoom_both_sides(self):
        placement = transform.zoom(self.placement, 1)
        self.assertAlmostEqual(placement.width / placement.height, 2)
        self.assertGreater(placement.width, 80)

    def test_zoom_one_side_only_without_lock(self):
        free = transform.zoom(self.placement, 1, "width", lock=False)
        locked = transform.zoom(self.placement, 1, "width", lock=True)
        self.assertEqual(free.height, 40)
        self.assertGreater(free.width, 80)
        self.assertGreater(locked.height, 40)

    def test_zoom_stops_at_limits(self):
        large = transform.zoom(self.placement, 1000)
        small = transform.zoom(self.placement, -1000)
        self.assertAlmostEqual(large.width, transform.MAX_SIDE)
        self.assertAlmostEqual(small.height, transform.MIN_SIDE)

    def test_zoom_never_goes_backwards(self):
        thin = Placement(0, 0, 600, 4)
        self.assertEqual(transform.zoom(thin, -1), thin)

    def test_rotation_wraps(self):
        placement = transform.rotate(Placement(0, 0, 10, 10, angle=179), 2)
        self.assertAlmostEqual(placement.angle, -179)

    def test_corners_turn_clockwise(self):
        x, y = transform.corners(transform.rotate(self.placement, 90))[0]
        self.assertAlmostEqual(x, 120)
        self.assertAlmostEqual(y, 60)

    def test_opacity_limits(self):
        self.assertEqual(transform.change_opacity(0.88, 0.05), 0.90)
        self.assertEqual(transform.change_opacity(0.16, -0.05), 0.15)


class HandleTest(unittest.TestCase):
    def setUp(self):
        self.straight = Placement(100, 100, 80, 40)
        self.turned = Placement(100, 100, 80, 40, angle=30)

    def assert_point(self, first, second):
        self.assertAlmostEqual(first[0], second[0])
        self.assertAlmostEqual(first[1], second[1])

    def test_grip_depends_on_place(self):
        self.assertEqual(transform.grip_at(self.straight, 141, 121), (1, 1))
        self.assertEqual(transform.grip_at(self.straight, 100, 79), (0, -1))
        self.assertEqual(transform.grip_at(self.straight, 110, 100), transform.MOVE)
        self.assertEqual(transform.grip_at(self.straight, 160, 100), transform.TURN)
        self.assertEqual(
            transform.grip_at(self.turned, *transform.handle_point(self.turned, (-1, 0))), (-1, 0)
        )

    def test_small_picture_can_still_be_moved(self):
        self.assertEqual(transform.grip_at(Placement(50, 50, 12, 12), 50, 50), transform.MOVE)

    def test_side_changes_one_axis(self):
        placement = transform.stretch(self.straight, (1, 0), 20, 5, lock=True)
        self.assertEqual((placement.width, placement.height), (100, 40))
        self.assertEqual((placement.center_x, placement.center_y), (110, 100))

    def test_opposite_corner_stays_when_picture_is_turned(self):
        for handle in transform.HANDLES:
            for lock in (False, True):
                changed = transform.stretch(self.turned, handle, 13, -7, lock=lock)
                opposite = (-handle[0], -handle[1])
                self.assert_point(
                    transform.handle_point(changed, opposite),
                    transform.handle_point(self.turned, opposite),
                )

    def test_free_corner_follows_mouse(self):
        x, y = transform.handle_point(self.turned, (1, 1))
        changed = transform.stretch(self.turned, (1, 1), 13, 9)
        self.assert_point(transform.handle_point(changed, (1, 1)), (x + 13, y + 9))

    def test_locked_corner_keeps_proportions(self):
        changed = transform.stretch(self.straight, (-1, -1), -40, -20, lock=True)
        self.assertAlmostEqual(changed.width, 120)
        self.assertAlmostEqual(changed.height, 60)

    def test_centered_stretch_keeps_center(self):
        changed = transform.stretch(self.straight, (1, 1), 10, 10, centered=True)
        self.assertEqual(changed, Placement(100, 100, 100, 60))

    def test_picture_never_turns_inside_out(self):
        for lock in (False, True):
            changed = transform.stretch(self.straight, (1, 1), -500, -500, lock=lock)
            self.assertAlmostEqual(min(changed.width, changed.height), transform.MIN_SIDE)

    def test_turn_follows_mouse_and_snaps(self):
        placement = transform.turn(self.straight, (200, 100), (100, 200))
        self.assertAlmostEqual(placement.angle, 90)
        x = 100 + 100 * math.cos(math.radians(40))
        y = 100 + 100 * math.sin(math.radians(40))
        self.assertAlmostEqual(transform.turn(self.straight, (200, 100), (x, y)).angle, 40)
        self.assertAlmostEqual(
            transform.turn(self.straight, (200, 100), (x, y), snap=True).angle, 45
        )

    def test_cursor_direction_turns_with_picture(self):
        self.assertEqual(transform.stretch_direction(self.straight, (1, 0)), 0)
        self.assertEqual(transform.stretch_direction(self.straight, (-1, -1)), 1)
        self.assertEqual(transform.stretch_direction(self.straight, (0, -1)), 2)
        self.assertEqual(transform.stretch_direction(self.straight, (1, -1)), 3)
        upright = transform.rotate(self.straight, 90)
        self.assertEqual(transform.stretch_direction(upright, (1, 0)), 2)


class RenderTest(unittest.TestCase):
    def test_controls_are_visible_on_pale_picture(self):
        placement = Placement(100, 100, 80, 40)
        area = transform.bounds(placement, 56)
        layered = np.full((area.height, area.width, 4), 1, dtype=np.uint8)
        result = render.with_controls(layered, area, placement)
        for point in (*transform.corners(placement), transform.knob_point(placement)):
            x, y = round(point[0]) - area.left, round(point[1]) - area.top
            self.assertEqual(result[y, x].tolist(), [255] * 4)
        self.assertEqual(result[2, 2].tolist(), [1] * 4)

    def test_whole_picture_fits_even_outside_screen(self):
        image = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
        pixels, area = render.placed_pixels(image, Placement(-50, -50, 20, 20))
        self.assertEqual(pixels.shape, (area.height, area.width, 4))
        self.assertTrue(area.contains(-60, -60))
        self.assertGreater((pixels[..., 3] > 0).sum(), 300)

    def test_layered_is_premultiplied_bgra(self):
        pixels = np.array([[[200, 100, 50, 255], [200, 100, 50, 0]]], dtype=np.uint8)
        result = render.to_layered(pixels, 0.5)
        blue, green, red, alpha = result[0, 0].tolist()
        self.assertEqual(alpha, 128)
        self.assertEqual((red, green, blue), (200 * 128 // 255, 100 * 128 // 255, 50 * 128 // 255))
        # A transparent pixel is invisible but still catches the mouse.
        self.assertEqual(result[0, 1].tolist(), [0, 0, 0, 1])
        self.assertEqual(render.to_layered(pixels, 0.5, catch_mouse=False)[0, 1, 3], 0)

    def test_palette_view_hides_background(self):
        table = render.color_table(Palette())
        pixels = np.array([[[255, 255, 255, 255], [250, 40, 30, 255]]], dtype=np.uint8)
        result = render.as_palette(pixels, table, PlanSettings())
        self.assertEqual(result[0, 0, 3], 0)
        self.assertIn(tuple(result[0, 1, :3].tolist()), DEFAULT_COLORS)
        self.assertEqual(result[0, 1, 3], 255)


if __name__ == "__main__":
    unittest.main()
