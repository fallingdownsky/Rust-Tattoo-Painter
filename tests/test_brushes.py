"""Brush measurement from screenshots and test stroke placement."""

import unittest

import numpy as np
from PIL import Image

from src.core.brushes import Probe, find_spot, measure
from src.core.calibration import CalibrationError
from src.core.palette import DEFAULT_COLORS, SKIP
from src.core.planner import SKIN, ColorMap, Rect, Stroke

BLACK = DEFAULT_COLORS[0]
CANVAS = Rect(50, 60, 350, 260)
STROKE = Stroke(0, ((100, 160), (200, 160)))


def screen(color=SKIN):
    return Image.new("RGB", (CANVAS.width, CANVAS.height), color)


def with_line(before, stroke, profile):
    """Screenshot after a stroke; profile gives ink density by distance from its center."""
    pixels = np.asarray(before).astype(float)
    (x0, y), (x1, _) = stroke.points
    row, x0, x1 = y - CANVAS.top, x0 - CANVAS.left, x1 - CANVAS.left
    for distance, density in enumerate(profile):
        for r in {row - distance, row + distance}:
            pixels[r, x0:x1 + 1] += (DEFAULT_COLORS[stroke.color] - pixels[r, x0:x1 + 1]) * density
    return Image.fromarray(np.rint(pixels).astype(np.uint8))


class MeasureTest(unittest.TestCase):
    def test_hard_brush(self):
        for reach in (1, 2, 6, 15):
            with self.subTest(reach=reach):
                after = with_line(screen(), STROKE, [1] * (reach + 1))
                brush, density = measure(screen(), after, CANVAS, STROKE, BLACK, 0.3)
                size = 2 * reach + 1
                self.assertEqual((brush.core, brush.px, brush.edge), (size, size, size))
                self.assertEqual(brush.position, 0.3)
                self.assertAlmostEqual(density, 1, delta=0.02)

    def test_soft_brush_has_three_diameters(self):
        after = with_line(screen(), STROKE, [1, 0.9, 0.7, 0.35, 0.2, 0.05])
        brush, _ = measure(screen(), after, CANVAS, STROKE, BLACK, 0)
        self.assertEqual((brush.core, brush.px, brush.edge), (3, 5, 9))

    def test_change_in_other_place_is_not_a_stroke(self):
        after = screen()
        after.paste((0, 0, 255), (0, 0, 300, 20))
        self.assertIsNone(measure(screen(), after, CANVAS, STROKE, BLACK, 0))


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.indices = np.full((150, 200), SKIP, dtype=np.int16)
        self.indices[20:120, 30:170] = 0
        self.probe = Probe(ColorMap(self.indices, 70, 80), CANVAS, list(DEFAULT_COLORS))

    def test_spot_lies_inside_one_color(self):
        self.indices[20:120, 100:170] = 5
        for width, length in ((3, 12), (20, 30), (30, 40)):
            color, left, top = find_spot(self.indices, width, length)
            spot = self.indices[top:top + width, left:left + length + width]
            self.assertEqual(spot.shape, (width, length + width))
            self.assertTrue((spot == color).all())
        self.assertIsNone(find_spot(self.indices, 90, 90))

    def test_strokes_stay_inside_picture_and_do_not_repeat(self):
        rows = []
        before = screen()
        for number, reach in enumerate((1, 3, 6)):
            stroke = self.probe.next_stroke(before)
            for x, y in stroke.points:
                self.assertEqual(self.indices[y - 80, x - 70], 0)
            after = with_line(before, stroke, [1] * (reach + 1))
            self.probe.add(number / 10, before, after)
            rows.append(stroke.points[0])
            before = after
        self.assertEqual(len(set(rows)), 3)
        self.assertEqual([brush.px for brush in self.probe.brushes()], [3, 7, 13])

    def test_stops_when_next_brush_has_no_room(self):
        before = screen()
        stroke = self.probe.next_stroke(before)
        self.probe.add(0, before, with_line(before, stroke, [1] * 30))
        self.assertIsNone(self.probe.next_stroke(before))

    def test_same_thickness_is_not_a_new_brush(self):
        before = screen()
        for number in range(2):
            stroke = self.probe.next_stroke(before)
            self.probe.add(number / 10, before, with_line(before, stroke, [1, 1]))
        self.assertEqual(len(self.probe.brushes()), 1)

    def test_pale_brush_is_dropped(self):
        before = screen()
        for number, profile in enumerate(([0.3], [1, 1, 1])):
            stroke = self.probe.next_stroke(before)
            self.probe.add(number / 10, before, with_line(before, stroke, profile))
        self.assertEqual([brush.px for brush in self.probe.brushes()], [5])

    def test_other_color_is_used_over_ready_paint(self):
        self.assertEqual(self.probe.next_stroke(screen()).color, 0)
        self.assertNotEqual(self.probe.next_stroke(screen(BLACK)).color, 0)

    def test_invisible_strokes_are_explained(self):
        self.probe.next_stroke(screen())
        self.probe.add(0, screen(), screen())
        with self.assertRaisesRegex(CalibrationError, "did not appear"):
            self.probe.brushes()


if __name__ == "__main__":
    unittest.main()
