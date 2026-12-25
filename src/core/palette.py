"""Tattoo editor palette and image quantization to its 32 colors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

COLUMNS = 4
ROWS = 8
SKIP = -1  # index of a pixel that will not be painted

RGB = tuple[int, int, int]

# Fallback colors in row order, left to right; calibration replaces them with sampled values.
DEFAULT_COLORS: tuple[RGB, ...] = (
    (35, 35, 39), (106, 110, 112), (178, 182, 184), (77, 44, 27),
    (111, 51, 33), (173, 78, 25), (198, 140, 76), (117, 44, 88),
    (118, 23, 34), (175, 37, 27), (245, 43, 32), (255, 79, 38),
    (252, 103, 8), (253, 140, 7), (255, 176, 21), (255, 212, 3),
    (201, 209, 36), (121, 179, 61), (38, 143, 65), (6, 93, 41),
    (24, 67, 41), (8, 173, 161), (2, 116, 135), (9, 167, 204),
    (76, 186, 254), (21, 91, 202), (26, 45, 109), (58, 49, 147),
    (96, 72, 162), (157, 110, 205), (206, 55, 140), (221, 106, 136),
)

_CHUNK = 65_536

# Chroma weight relative to lightness. At 1, light gray turns yellow (no white in the
# palette) and dark gray turns brown. At 3, gray stays gray.
_CHROMA_WEIGHT = 3.0

_LMS = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_LAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.4072426305, -0.4331466736],
])


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0–255 (..., 3) -> OKLab, where distance better matches human perception."""
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return np.cbrt(linear @ _LMS.T) @ _LAB.T


class Palette:
    """32 colors with nearest-color lookup."""

    def __init__(self, colors: Sequence[RGB] = DEFAULT_COLORS) -> None:
        array = np.asarray(colors)
        if array.shape != (COLUMNS * ROWS, 3):
            raise ValueError(f"Expected {COLUMNS * ROWS} RGB colors, got: {array.shape}")
        if array.min() < 0 or array.max() > 255:
            raise ValueError("Color components must be between 0 and 255")
        self.colors = array.astype(np.uint8)
        self._lab = rgb_to_oklab(self.colors)
        self._weights = np.array([1.0, _CHROMA_WEIGHT, _CHROMA_WEIGHT])

    @property
    def lightness(self) -> np.ndarray:
        """Perceived lightness of each color: 0 is black, 1 is white."""
        return self._lab[:, 0]

    def light_to_dark(self) -> list[int]:
        """Color indices in painting layer order."""
        return np.argsort(-self.lightness, kind="stable").tolist()

    def quantize(self, rgb: np.ndarray, paint: np.ndarray, dither: bool = False) -> np.ndarray:
        """Color indices (H, W); pixels outside the paint mask are SKIP."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or paint.shape != rgb.shape[:2]:
            raise ValueError("Expected rgb (H, W, 3) and mask (H, W)")
        if dither:
            return self._floyd_steinberg(rgb, paint)
        result = np.full(paint.shape, SKIP, dtype=np.int16)
        result[paint] = self._nearest(rgb[paint])
        return result

    def _nearest(self, rgb: np.ndarray) -> np.ndarray:
        result = np.empty(len(rgb), dtype=np.int16)
        for start in range(0, len(rgb), _CHUNK):
            lab = rgb_to_oklab(rgb[start:start + _CHUNK])
            delta = (lab[:, None, :] - self._lab[None, :, :]) * self._weights
            distance = (delta ** 2).sum(axis=2)
            result[start:start + _CHUNK] = distance.argmin(axis=1)
        return result

    def _floyd_steinberg(self, rgb: np.ndarray, paint: np.ndarray) -> np.ndarray:
        height, width = paint.shape
        work = rgb.astype(np.float64)
        result = np.full(paint.shape, SKIP, dtype=np.int16)
        for y in range(height):
            for x in np.flatnonzero(paint[y]):
                color = np.clip(work[y, x], 0, 255)
                index = int(self._nearest(color[None, :])[0])
                result[y, x] = index
                error = color - self.colors[index]
                for dx, dy, weight in ((1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and ny < height and paint[ny, nx]:
                        work[ny, nx] += error * weight / 16
        return result
