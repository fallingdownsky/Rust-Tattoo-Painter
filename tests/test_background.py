"""Background removal: uneven backgrounds, faint lines, frames, gaps, and fringe."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.core.background import label, remove_background

SIDE = 200
SQUARE = np.s_[60:140, 60:140]


def with_square(backdrop, color=(10, 10, 10)):
    """80×80 square centered on a backdrop: a scalar, color, or 200×200×3 array."""
    pixels = np.empty((SIDE, SIDE, 3))
    pixels[:] = backdrop
    pixels[SQUARE] = color
    return pixels


def to_image(pixels):
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


class LabelTest(unittest.TestCase):
    def test_letter_u_is_one_area(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[1:9, 1] = mask[1:9, 5] = mask[8, 1:6] = True
        labels, count = label(mask)
        self.assertEqual(count, 1)
        self.assertTrue(np.array_equal(labels > 0, mask))

    def test_diagonal_neighbours(self):
        mask = np.eye(6, dtype=bool)
        self.assertEqual(label(mask)[1], 6)
        self.assertEqual(label(mask, diagonal=True)[1], 1)
        self.assertEqual(label(mask[:, ::-1], diagonal=True)[1], 1)

    def test_rows_do_not_wrap_around(self):
        mask = np.zeros((2, 5), dtype=bool)
        mask[0, 4] = mask[1, 0] = True
        self.assertEqual(label(mask, diagonal=True)[1], 2)

    def test_empty_mask(self):
        self.assertEqual(label(np.zeros((3, 3), dtype=bool))[1], 0)


class BackgroundTest(unittest.TestCase):
    def assert_only_square(self, image, tolerance=30):
        result = remove_background(image, tolerance)
        expected = np.zeros((SIDE, SIDE), dtype=bool)
        expected[SQUARE] = True
        painted = np.asarray(result.convert("RGBA"))[..., 3] > 0
        self.assertTrue(np.array_equal(painted, expected))
        return result

    def test_uneven_noisy_background(self):
        shade = np.linspace(190, 250, SIDE)[None, :, None]
        noise = np.random.default_rng(1).integers(-6, 7, (SIDE, SIDE, 1))
        self.assert_only_square(to_image(with_square(shade + noise)))

    def test_faint_line_across_background(self):
        pixels = with_square((225, 225, 220))
        pixels[30] = pixels[30] - 35
        self.assert_only_square(to_image(pixels))

    def test_dark_frame_around_picture(self):
        pixels = with_square(245)
        pixels[:2] = pixels[-2:] = 60
        pixels[:, :2] = pixels[:, -2:] = 60
        self.assert_only_square(to_image(pixels))

    def test_same_color_hole_inside_picture_is_background(self):
        blue = (120, 170, 220)
        pixels = with_square(blue, (200, 30, 30))
        pixels[80:120, 80:120] = blue
        alpha = np.asarray(remove_background(to_image(pixels), 30))[..., 3]
        self.assertFalse(alpha[80:120, 80:120].any())
        self.assertTrue(alpha[65:75, 65:135].all())

    def test_pale_fill_inside_outline_is_kept(self):
        pixels = with_square(255)
        pixels[65:135, 65:135] = 228
        self.assert_only_square(to_image(pixels))

    def test_no_background_colored_border_is_left(self):
        red, blue = (220, 30, 30), (90, 140, 230)
        image = Image.new("RGB", (800, 800), blue)
        ImageDraw.Draw(image).ellipse((200, 200, 600, 600), fill=red)
        result = remove_background(image.resize((200, 200), Image.Resampling.BOX), 30)
        pixels = np.asarray(result).astype(int)
        painted = pixels[..., 3] > 0
        self.assertAlmostEqual(painted.sum() / (np.pi * 50 ** 2), 1, delta=0.04)
        self.assertLessEqual(np.abs(pixels[painted][:, :3] - red).max(), 8)

    def test_picture_without_plain_background_is_untouched(self):
        noise = np.random.default_rng(2).integers(0, 256, (SIDE, SIDE, 3))
        for image in (to_image(noise), Image.new("RGB", (20, 20), "black")):
            self.assertIs(remove_background(image, 30), image)

    def test_transparent_background_is_untouched(self):
        image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((30, 30, 70, 70), fill="white")
        self.assertIs(remove_background(image, 30), image)

    def test_zero_turns_it_off(self):
        image = to_image(with_square(255))
        self.assertIs(remove_background(image, 0), image)


if __name__ == "__main__":
    unittest.main()
