"""Preview images for the application window."""

from __future__ import annotations

import io

from PIL import Image

from src.core.palette import RGB
from src.core.planner import SKIN, Placement, Rect, place_image

_MAX_SIDE = 640


def original_preview(
    image: Image.Image, placement: Placement, canvas: Rect, background: RGB = SKIN
) -> Image.Image:
    """Original image on the canvas, before quantization to 32 colors."""
    result = Image.new("RGB", (canvas.width, canvas.height), background)
    placed = place_image(image, placement, canvas)
    if placed is not None:
        pixels, left, top = placed
        picture = Image.fromarray(pixels)
        result.paste(picture, (left - canvas.left, top - canvas.top), picture)
    return result


def to_png(image: Image.Image) -> bytes:
    small = image.copy()
    small.thumbnail((_MAX_SIDE, _MAX_SIDE))
    buffer = io.BytesIO()
    small.save(buffer, "PNG")
    return buffer.getvalue()
