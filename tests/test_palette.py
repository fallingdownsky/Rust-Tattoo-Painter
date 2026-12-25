"""Palette and quantization tests."""

import numpy as np
import pytest

from src.core.palette import DEFAULT_COLORS, SKIP, Palette


def quantize_one(color, palette=None):
    pixels = np.array([[color]], dtype=np.uint8)
    return int((palette or Palette()).quantize(pixels, np.ones((1, 1), bool))[0, 0])


@pytest.mark.parametrize("index", range(32))
def test_palette_color_maps_to_itself(index):
    assert quantize_one(DEFAULT_COLORS[index]) == index


@pytest.mark.parametrize(
    ("color", "expected"),
    [((0, 0, 0), 0), ((235, 235, 235), 2), ((255, 0, 0), 10), ((0, 0, 90), 26)],
)
def test_nearest_color(color, expected):
    assert quantize_one(color) == expected


def test_every_gray_stays_gray():
    grays = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(1, 256, 3)
    result = Palette().quantize(grays, np.ones((1, 256), bool))
    assert set(result.ravel().tolist()) == {0, 1, 2}


def test_calibrated_colors_are_used():
    colors = list(DEFAULT_COLORS)
    colors[31] = (250, 250, 250)
    assert quantize_one((255, 255, 255), Palette(colors)) == 31


def test_masked_pixels_are_skipped():
    pixels = np.zeros((1, 2, 3), dtype=np.uint8)
    result = Palette().quantize(pixels, np.array([[True, False]]))
    assert result.tolist() == [[0, SKIP]]


def test_dither_mixes_colors_only_when_enabled():
    pixels = np.full((16, 16, 3), (142, 146, 148), dtype=np.uint8)
    paint = np.ones((16, 16), bool)
    palette = Palette()
    assert len(np.unique(palette.quantize(pixels, paint))) == 1
    mixed = palette.quantize(pixels, paint, dither=True)
    assert len(np.unique(mixed)) > 1
    # The area-weighted average should stay close to the original color.
    assert np.abs(palette.colors[mixed].mean(axis=(0, 1)) - pixels[0, 0]).max() < 8


def test_dither_does_not_touch_skipped_pixels():
    pixels = np.full((8, 8, 3), 142, dtype=np.uint8)
    paint = np.ones((8, 8), bool)
    paint[:, 4] = False
    result = Palette().quantize(pixels, paint, dither=True)
    assert (result[:, 4] == SKIP).all()
    assert (result[paint] != SKIP).all()


def test_light_to_dark_order():
    palette = Palette()
    order = palette.light_to_dark()
    assert sorted(order) == list(range(32))
    assert order[-1] == 0
    assert (np.diff(palette.lightness[order]) <= 0).all()


@pytest.mark.parametrize("colors", [DEFAULT_COLORS[:31], [(0, 0, 300)] * 32])
def test_bad_palette_is_rejected(colors):
    with pytest.raises(ValueError):
        Palette(colors)
