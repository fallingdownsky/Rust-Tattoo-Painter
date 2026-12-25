"""Calibration geometry: palette cells and colors, slider, and image placement."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.config import Config, Point
from src.core.palette import COLUMNS, DEFAULT_COLORS, RGB, ROWS
from src.core.planner import Rect

_MIN_CELL_STEP = 6  # px; closer points indicate incorrect calibration
_FRAME = 215  # selection border brightness; even the lightest palette color is darker
_TOP_BUTTONS = 0.12  # upper fraction of the game window: save, undo, and camera controls


class CalibrationError(ValueError):
    """Invalid calibration points; the message can be shown to the user."""


@dataclass(frozen=True, slots=True)
class Layout:
    """The only locations the program is allowed to click."""

    canvas: Rect
    cells: tuple[Point, ...]
    sliders: tuple[Point, ...]  # one point for each brush in the plan

    @classmethod
    def from_config(
        cls, config: Config, canvas: Rect | None = None, positions: Iterable[float] = (0.0,)
    ) -> Layout:
        """Use the saved canvas if omitted; positions are brush sizes on the slider."""
        canvas = canvas or config.canvas
        missing = config.missing()
        if canvas is None:
            missing.append("image placement")
        if missing:
            raise CalibrationError("Not ready: " + ", ".join(missing))
        layout = cls(
            canvas,
            tuple(palette_cells(config.palette_first, config.palette_last)),
            tuple(slider_point(config.slider_start, config.slider_end, p) for p in positions),
        )
        if canvas.right > panel_left(config):
            raise CalibrationError(
                "The image area overlaps the Color or Size panel. Place the image again"
            )
        return layout

    def zone_at(self, x: int, y: int) -> str | None:
        """Allowed zone name, or None if clicking here is forbidden."""
        if _contains(self.canvas, x, y):
            return "canvas"
        if (x, y) in self.cells:
            return "palette"
        return "slider" if (x, y) in self.sliders else None


def palette_cells(first: Point, last: Point) -> list[Point]:
    """Centers of all 32 cells from the top-left and bottom-right cell centers."""
    step_x = (last[0] - first[0]) / (COLUMNS - 1)
    step_y = (last[1] - first[1]) / (ROWS - 1)
    if min(step_x, step_y) < _MIN_CELL_STEP:
        raise CalibrationError(
            "The points are too close. The first is the top-left color, "
            "the second is the bottom-right color"
        )
    return [
        (round(first[0] + column * step_x), round(first[1] + row * step_y))
        for row in range(ROWS) for column in range(COLUMNS)
    ]


def palette_area(cells: list[Point]) -> Rect:
    """Palette capture area with a margin; keep the cursor outside it."""
    margin = max(cells[1][0] - cells[0][0], cells[COLUMNS][1] - cells[0][1])
    (left, top), (right, bottom) = cells[0], cells[-1]
    return Rect(left - margin, top - margin, right + margin, bottom + margin)


def sample_colors(image: Image.Image, area: Rect, cells: list[Point]) -> list[RGB]:
    """Cell center colors: a 5×5 median avoids highlights and the selection border."""
    pixels = np.asarray(image.convert("RGB"))
    colors = []
    for x, y in cells:
        row, column = y - area.top, x - area.left
        patch = pixels[max(0, row - 2):row + 3, max(0, column - 2):column + 3]
        colors.append(tuple(int(v) for v in np.median(patch.reshape(-1, 3), axis=0)))
    return colors


def selected_cell(image: Image.Image, area: Rect, cells: list[Point]) -> int | None:
    """Index of the color with a white selection border; None if none is visible.

    Calibration points may be off-center, so search beyond the expected cell edges.
    """
    white = np.asarray(image.convert("RGB")).min(axis=2) >= _FRAME
    half_x = (cells[1][0] - cells[0][0]) / 2
    half_y = (cells[COLUMNS][1] - cells[0][1]) / 2

    def has_line(x: float, y0: float, y1: float) -> bool:
        part = white[round(y0):round(y1) + 1, round(x - 0.4 * half_x):round(x + 0.4 * half_x) + 1]
        return part.mean(axis=1).max(initial=0) > 0.9

    found = []
    for index, (x, y) in enumerate(cells):
        x, y = x - area.left, y - area.top
        above = has_line(x, y - 1.4 * half_y, y - 0.5 * half_y)
        if above and has_line(x, y + 0.5 * half_y, y + 1.4 * half_y):
            found.append(index)
    return found[0] if len(found) == 1 else None


def palette_problem(colors: list[RGB]) -> str | None:
    """Explain why captured colors do not resemble the palette, or return None."""
    if len(set(colors)) < len(colors) * 0.8:
        return "Too many identical colors: the points may be outside the palette"
    difference = np.abs(np.array(colors) - np.array(DEFAULT_COLORS)).mean()
    if difference > 40:
        return "Colors differ significantly from the Rust palette: check the points, HDR, and display filters"
    return None


def slider_point(start: Point, end: Point, position: float) -> Point:
    """Slider point: 0 is the start, 1 is the end."""
    if abs(end[0] - start[0]) + abs(end[1] - start[1]) < 20:
        raise CalibrationError("The slider start and end are too close")
    return (
        round(start[0] + (end[0] - start[0]) * position),
        round(start[1] + (end[1] - start[1]) * position),
    )


def panel_left(config: Config) -> int:
    """Left edge of the Tools panel: never paint to its right, where SAVE AND EXIT is."""
    half_cell = (config.palette_last[0] - config.palette_first[0]) / (COLUMNS - 1) / 2
    return round(min(
        config.palette_first[0] - half_cell, config.slider_start[0], config.slider_end[0]
    ))


def paint_area(config: Config, wanted: Rect, window: Rect, top_buttons: bool = True) -> Rect:
    """Part of wanted inside the game window that avoids the panel and top buttons."""
    top = window.top + (round(window.height * _TOP_BUTTONS) if top_buttons else 0)
    right = window.right
    if config.palette_first and config.palette_last and config.slider_start and config.slider_end:
        right = min(right, panel_left(config))
    left, top = max(wanted.left, window.left), max(wanted.top, top)
    right, bottom = min(wanted.right, right), min(wanted.bottom, window.bottom)
    if right <= left or bottom <= top:
        raise CalibrationError("Cannot paint here: this is a panel, a game button, or another window")
    return Rect(left, top, right, bottom)


def canvas_from_corners(a: Point, b: Point) -> Rect:
    """Canvas from two opposite corners, in either order."""
    left, right = sorted((a[0], b[0]))
    top, bottom = sorted((a[1], b[1]))
    if right - left < 40 or bottom - top < 40:
        raise CalibrationError("The canvas is smaller than 40 px. Specify two opposite corners")
    return Rect(left, top, right + 1, bottom + 1)


def _contains(area: Rect, x: int, y: int) -> bool:
    return area.left <= x < area.right and area.top <= y < area.bottom
