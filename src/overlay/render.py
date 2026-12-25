"""Overlay pixels: placed image, 32 colors, frame, and opacity."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from src.core.palette import Palette
from src.core.planner import Placement, PlanSettings, Rect, paint_mask, place_image
from src.overlay.transform import HANDLES, bounds, corners, handle_point, knob_point

_FRAME = (88, 166, 255, 255)
_WHITE = (255, 255, 255, 255)
_HANDLE_PX, _KNOB_PX = 5, 6  # half the handle side length and rotation knob radius
_LEVELS = 32  # channel levels in the color lookup table


def placed_pixels(
    image: Image.Image, placement: Placement, margin: int = 2
) -> tuple[np.ndarray, Rect]:
    """Return the RGBA image and its screen area, including the margin."""
    area = bounds(placement, margin)
    result = np.zeros((area.height, area.width, 4), dtype=np.uint8)
    placed = place_image(image, placement, area)
    if placed is not None:
        pixels, left, top = placed
        y, x = top - area.top, left - area.left
        result[y:y + pixels.shape[0], x:x + pixels.shape[1]] = pixels
    return result, area


def color_table(palette: Palette) -> np.ndarray:
    """Precompute nearest palette colors to keep the overlay responsive."""
    levels = np.arange(_LEVELS) * 8 + 4
    grid = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1)
    grid = grid.reshape(_LEVELS, _LEVELS * _LEVELS, 3)
    indices = palette.quantize(grid, np.ones(grid.shape[:2], dtype=bool))
    return palette.colors[indices.reshape(-1)]


def as_palette(pixels: np.ndarray, table: np.ndarray, settings: PlanSettings) -> np.ndarray:
    """Approximate 32-color view: hide the background without the plan's edge cleanup."""
    levels = pixels[..., :3].astype(np.int32) >> 3
    index = (levels[..., 0] * _LEVELS + levels[..., 1]) * _LEVELS + levels[..., 2]
    result = np.empty_like(pixels)
    result[..., :3] = table[index]
    result[..., 3] = np.where(paint_mask(pixels, settings), 255, 0)
    return result


def with_frame(pixels: np.ndarray, area: Rect, placement: Placement) -> np.ndarray:
    """Add the image outline."""
    picture = Image.fromarray(pixels)
    points = [(x - area.left, y - area.top) for x, y in corners(placement)]
    ImageDraw.Draw(picture).line([*points, points[0]], fill=_FRAME, width=2)
    return np.array(picture)


def with_controls(layered: np.ndarray, area: Rect, placement: Placement) -> np.ndarray:
    """Draw the frame, resize handles, and rotation knob over prepared BGRA pixels.

    Draw after applying opacity so handles remain visible even on a faint image.
    """
    def inside(point: tuple[float, float]) -> tuple[float, float]:
        return point[0] - area.left, point[1] - area.top

    def around(point: tuple[float, float], size: int) -> tuple[float, float, float, float]:
        x, y = inside(point)
        return x - size, y - size, x + size, y + size

    frame = (_FRAME[2], _FRAME[1], _FRAME[0], 255)
    picture = Image.fromarray(layered)
    draw = ImageDraw.Draw(picture)
    outline = [inside(point) for point in corners(placement)]
    knob = knob_point(placement)
    draw.line([*outline, outline[0]], fill=frame, width=2)
    draw.line([inside(handle_point(placement, (0, -1))), inside(knob)], fill=frame, width=2)
    for handle in HANDLES:
        box = around(handle_point(placement, handle), _HANDLE_PX)
        draw.rectangle(box, fill=_WHITE, outline=frame, width=2)
    draw.ellipse(around(knob, _KNOB_PX), fill=_WHITE, outline=frame, width=2)
    return np.array(picture)


def to_layered(pixels: np.ndarray, opacity: float, catch_mouse: bool = True) -> np.ndarray:
    """RGBA -> BGRA with premultiplied alpha for UpdateLayeredWindow.

    With catch_mouse, transparent pixels get alpha 1: invisible, but they catch the mouse.
    """
    wide = pixels.astype(np.uint16)
    alpha = wide[..., 3] * round(opacity * 255) // 255
    result = np.empty_like(pixels)
    result[..., :3] = wide[..., 2::-1] * alpha[..., None] // 255
    result[..., 3] = np.maximum(alpha, 1) if catch_mouse else alpha
    return result
