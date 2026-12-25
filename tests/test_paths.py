"""Brush paths: outlines, fills, and narrow regions."""

import unittest

import numpy as np

from src.core.paths import (
    Brush, brush_rows, color_paths, dilate, erode, fill_rows, join, simplify, thin, trace,
)


def shape(*boxes, size=(80, 80)):
    """Mask from rectangles (x0, y0, x1, y1), with exclusive endpoints."""
    mask = np.zeros(size, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


class BrushTest(unittest.TestCase):
    def test_erode_then_dilate_restores_square(self):
        mask = shape((20, 20, 60, 60))
        rows = brush_rows(6)
        self.assertTrue(np.array_equal(dilate(erode(mask, rows), rows), mask))

    def test_brush_does_not_fit_across_edge_of_canvas(self):
        centers = erode(np.ones((30, 30), dtype=bool), brush_rows(7))
        self.assertFalse(centers[2].any() or centers[:, 2].any())
        self.assertTrue(centers[3:27, 3:27].all())


class LineTest(unittest.TestCase):
    def test_square_outline_is_one_closed_line(self):
        ring = shape((10, 10, 40, 40)) & ~shape((11, 11, 39, 39))
        paths = trace(ring)
        self.assertEqual(len(paths), 1)
        path = simplify(paths[0])
        self.assertEqual(path[0], path[-1])
        self.assertEqual(set(path), {(10, 10), (39, 10), (39, 39), (10, 39)})

    def test_staircase_becomes_straight(self):
        path = [(x, x // 2) for x in range(41)]
        self.assertEqual(simplify(path), [(0, 0), (40, 20)])

    def test_thick_line_becomes_thin(self):
        line = thin(shape((10, 30, 70, 35)))
        self.assertLess(line.sum(), 70)
        self.assertGreater(line.any(axis=0).sum(), 50)

    def test_slanted_line_two_pixels_thick_survives(self):
        mask = np.zeros((60, 60), dtype=bool)
        for i in range(50):
            mask[i, i:i + 2] = True
        self.assertGreater(thin(mask).any(axis=1).sum(), 40)

    def test_fill_rows_are_not_further_apart_than_step(self):
        rows = [path[0][1] for path in fill_rows(shape((10, 10, 60, 60)), 4)]
        self.assertEqual(set(np.diff(rows).tolist()), {4})


class JoinTest(unittest.TestCase):
    def test_rows_become_one_zigzag(self):
        rows = [[(10, y), (40, y)] for y in range(10, 40, 5)]
        (line,) = join(rows, shape((5, 5, 50, 50)))
        self.assertEqual(line[:4], [(10, 10), (40, 10), (40, 15), (10, 15)])
        self.assertEqual(len(line), 12)

    def test_never_crosses_unsafe_place(self):
        rows = [[(10, 10), (40, 10)], [(10, 20), (40, 20)]]
        safe = shape((5, 5, 50, 14), (5, 16, 50, 30))
        self.assertEqual(join(rows, safe), rows)


class ColorPathsTest(unittest.TestCase):
    def painted(self, target, allowed=None, brushes=(Brush.hard(6),), diameter="px"):
        """Painted mask and paths as (brush index, points) pairs."""
        allowed = target if allowed is None else allowed
        paths = color_paths(target, allowed, brushes, 0.5)
        result = np.zeros_like(target)
        for i, brush in enumerate(brushes):
            centers = np.zeros_like(target)
            for path in (path for number, path in paths if number == i):
                for (x0, y0), (x1, y1) in zip(path, path[1:] or path):
                    count = max(abs(x1 - x0), abs(y1 - y0)) + 1
                    ys = np.rint(np.linspace(y0, y1, count)).astype(int)
                    centers[ys, np.rint(np.linspace(x0, x1, count)).astype(int)] = True
            result |= dilate(centers, brush_rows(getattr(brush, diameter)))
        return result, paths

    def test_square_is_one_stroke(self):
        target = shape((10, 10, 70, 70))
        painted, paths = self.painted(target)
        self.assertEqual(len(paths), 1)
        self.assertTrue(np.array_equal(painted, target))

    def test_large_brush_paints_middle_and_small_one_paints_edge(self):
        target = shape((10, 10, 110, 110), size=(120, 120))
        painted, paths = self.painted(target, brushes=tuple(map(Brush.hard, (3, 6, 20))))
        self.assertEqual({number for number, _ in paths}, {1, 2})
        self.assertFalse((painted & ~target).any())
        self.assertLess((target & ~painted).sum(), 10)
        self.assertLess(len(paths), 8)

    def test_pale_edge_of_large_brush_stays_inside(self):
        target = shape((10, 10, 110, 110), size=(120, 120))
        brushes = (Brush.hard(4), Brush(0.5, 16, 12, 22))
        painted, paths = self.painted(target, brushes=brushes, diameter="edge")
        self.assertEqual({number for number, _ in paths}, {0, 1})
        self.assertFalse((painted & ~target).any())

    def test_hairline_is_drawn_with_smallest_brush(self):
        target = shape((10, 10, 110, 60), (10, 80, 110, 82), size=(120, 120))
        _, paths = self.painted(target, brushes=tuple(map(Brush.hard, (2, 6, 20))))
        lines = [number for number, path in paths if path[0][1] >= 78]
        self.assertEqual(lines, [0])

    def test_narrow_gap_between_shapes_stays_open(self):
        """Brushes used to extend beyond the edge, merging these gaps into a blob."""
        target = shape((10, 10, 35, 60), (37, 10, 62, 60))
        painted, _ = self.painted(target)
        self.assertFalse(painted[:, 35:37].any())
        self.assertTrue(painted[target].all())

    def test_thin_line_is_drawn_once(self):
        painted, paths = self.painted(shape((10, 30, 70, 32)))
        self.assertEqual(len(paths), 1)
        self.assertTrue(painted[31, 12:68].all())

    def test_slanted_edge_is_not_a_staircase(self):
        y, x = np.mgrid[:80, :80]
        target = (x > 10) & (y < 70) & (y > x)
        painted, _ = self.painted(target)
        wrong = painted != target
        # Errors occur only at the sharpest corners, which a round brush cannot reach.
        self.assertLess(wrong.sum(), target.sum() * 0.03)

    def test_light_color_goes_under_dark_neighbour(self):
        target = shape((10, 10, 40, 60))
        painted, _ = self.painted(target, shape((10, 10, 70, 60)))
        self.assertTrue(painted[target].all())
        self.assertTrue(painted[20:50, 40].all())


if __name__ == "__main__":
    unittest.main()
