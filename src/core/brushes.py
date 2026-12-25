"""Measure brushes automatically from screenshots before and after test strokes.

Place strokes inside areas that will be painted anyway. Each stroke is thicker
than the last; if it does not fit the artwork, that brush size is not needed.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.core.calibration import CalibrationError
from src.core.palette import RGB, SKIP
from src.core.paths import Brush
from src.core.planner import ColorMap, Rect, Stroke

# Size slider positions: each brush is about 1.5–2 times thicker than the previous one.
POSITIONS = (0.01, 0.05, 0.13, 0.3, 0.6, 1.0)

# Preview estimates used before any brush has been measured.
GUESS = tuple(
    Brush(position, px, max(1.0, 0.7 * px), 1.3 * px)
    for position, px in zip(POSITIONS, (2.5, 3.5, 5.0, 8.0, 13.0, 21.0))
)

_FIRST_SPOTS = ((7, 12), (3, 12), (1, 8))  # spot width and length before brush measurement
_GROWTH = 2  # maximum thickness multiplier for the next brush
_VISIBLE = 24  # minimum color-channel change for a visible stroke
_NOISE = 12  # smaller changes can come from the game itself
_LOW_CONTRAST = 90  # sum across channels; the intended color is too faint below this
_MIN_DENSITY = 0.5  # this much fainter than the others would turn black into gray


class Probe:
    """Choose test stroke locations and collect measured brushes."""

    def __init__(self, colors: ColorMap, canvas: Rect, palette: list[RGB]) -> None:
        self._free = colors.indices.copy()
        self._left, self._top = colors.left, colors.top
        self._canvas = canvas
        self._palette = palette
        self._stroke: Stroke | None = None
        self._found: list[tuple[Brush, float]] = []

    def next_stroke(self, screen: Image.Image) -> Stroke | None:
        """Return a stroke for the next brush, or None if there is no room left."""
        for width, length in self._sizes():
            if spot := find_spot(self._free, width, length):
                break
        else:
            return None
        color, left, top = spot
        self._free[top:top + width, left:left + length + width] = SKIP
        x0, y = self._left + left + width // 2, self._top + top + width // 2
        points = ((x0, y), (x0 + length - 1, y))
        self._stroke = Stroke(self._visible(color, screen, points), points)
        return self._stroke

    def add(self, position: float, before: Image.Image, after: Image.Image) -> None:
        """Measure the last stroke from canvas screenshots."""
        color = self._palette[self._stroke.color]
        found = measure(before, after, self._canvas, self._stroke, color, position)
        # No thicker than before: the game did not accept the new size; skip this brush.
        if found and (not self._found or found[0].px > self._found[-1][0].px):
            self._found.append(found)

    def brushes(self) -> list[Brush]:
        if not self._found:
            raise CalibrationError(
                "The test stroke did not appear. Check the editor: select Brush and set "
                "Opacity to 1.00"
            )
        best = max(density for _, density in self._found)
        return [brush for brush, density in self._found if density >= _MIN_DENSITY * best]

    def _sizes(self) -> tuple[tuple[int, int], ...]:
        if not self._found:
            return _FIRST_SPOTS
        width = round(_GROWTH * self._found[-1][0].edge) + 2
        return ((width, max(12, round(1.5 * width))),)

    def _visible(self, own: int, screen: Image.Image, points: tuple) -> int:
        """Use the artwork color here, or the most visible color if contrast is too low."""
        (x0, y), (x1, _) = points
        pixels = np.asarray(screen.convert("RGB")).astype(int)
        line = pixels[y - self._canvas.top, x0 - self._canvas.left:x1 - self._canvas.left + 1]
        contrast = np.abs(np.array(self._palette) - np.median(line, axis=0)).sum(axis=1)
        return own if contrast[own] >= _LOW_CONTRAST else int(contrast.argmax())


def find_spot(indices: np.ndarray, width: int, length: int) -> tuple[int, int, int] | None:
    """Color, x, and y of a solid-color rectangle measuring (length + width) × width."""
    colors, counts = np.unique(indices[indices != SKIP], return_counts=True)
    for color in colors[np.argsort(-counts)].tolist():
        spots = np.argwhere(_filled(indices == color, width, length + width))
        if len(spots):
            top, left = spots[0].tolist()
            return color, left, top
    return None


def measure(
    before: Image.Image, after: Image.Image, area: Rect, stroke: Stroke, color: RGB,
    position: float,
) -> tuple[Brush, float] | None:
    """Brush and ink density (1 is solid color); None if no stroke is visible."""
    old = np.asarray(before.convert("RGB")).astype(int)
    new = np.asarray(after.convert("RGB")).astype(int)
    (x0, y), (x1, _) = stroke.points
    # Exclude the rounded stroke ends.
    quarter = (x1 - x0) // 4
    columns = slice(x0 + quarter - area.left, x1 - quarter - area.left + 1)
    profile = np.median(np.abs(new - old).max(axis=2)[:, columns], axis=1)
    # A thin stroke may appear a pixel or two above or below the cursor.
    first = max(0, y - area.top - 2)
    center = first + int(profile[first:y - area.top + 3].argmax())
    peak = float(profile[center])
    if peak < _VISIBLE:
        return None

    def width(share: float) -> float:
        """Width of the continuous region around the stroke center."""
        gaps = np.flatnonzero(profile < max(_NOISE, share * peak))
        above = gaps[gaps < center].max(initial=-1)
        below = gaps[gaps > center].min(initial=len(profile))
        return float(below - above - 1)

    px = width(0.5)
    brush = Brush(position, px, width(0.85), min(width(0.15), 2 * px + 2))
    expected = np.abs(np.array(color) - np.median(old[center, columns], axis=0)).max()
    return brush, peak / max(float(expected), 1.0)


def _filled(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """True at the top-left corner of each completely filled rectangle."""
    if height > mask.shape[0] or width > mask.shape[1]:
        return np.zeros((0, 0), dtype=bool)
    total = np.pad(mask, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
    count = (
        total[height:, width:] - total[:-height, width:]
        - total[height:, :-width] + total[:-height, :-width]
    )
    return count == height * width
