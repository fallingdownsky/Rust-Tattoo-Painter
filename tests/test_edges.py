"""Edge cleanup tests: JPEG noise, blur, and thin lines."""

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.core.edges import clean_edges, restore_lines
from src.core.palette import Palette
from src.core.paths import Brush
from src.core.planner import Placement, PlanSettings, Rect, build_plan

RED, SLATE = (244, 67, 54), (55, 71, 79)


def logo_as_jpeg():
    """Two-color logo with antialiased edges and compression noise."""
    image = Image.new("RGB", (1200, 1200), "white")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((120, 120, 1080, 1080), 160, fill=RED)
    draw.polygon([(500, 250), (800, 250), (740, 520), (560, 520)], fill=SLATE)
    draw.ellipse((400, 650, 600, 850), fill=SLATE)
    data = io.BytesIO()
    image.resize((300, 300), Image.Resampling.LANCZOS).save(data, "JPEG", quality=75)
    return Image.open(data).convert("RGBA")


def plan_logo(**settings):
    return build_plan(
        logo_as_jpeg(), Placement(150, 150, 300, 300), Rect(0, 0, 300, 300),
        Palette(), PlanSettings(brushes=(Brush.hard(6),), **settings),
    )


def test_noisy_two_color_jpeg_does_not_waste_strokes():
    clean, raw = plan_logo(), plan_logo(remove_fringe=False)
    # Heavy noise cannot be removed completely, but extra colors use little mouse travel.
    main = [s for s in clean.strokes if s.color in (0, 11)]
    assert {s.color for s in main} == {0, 11}
    assert sum(s.length for s in main) > 0.9 * sum(s.length for s in clean.strokes)
    assert len(clean.strokes) < len(raw.strokes)


@pytest.mark.parametrize("radius", [2, 4])
def test_thin_line_and_hard_edges_do_not_change(radius):
    image = Image.new("RGBA", (60, 60), RED)
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 0, 59, 59), fill=SLATE)
    draw.line((15, 0, 15, 59), fill="black")
    draw.line((0, 0, 59, 59), fill=(255, 212, 3))
    pixels = np.asarray(image)
    assert np.array_equal(clean_edges(pixels, radius), pixels)


def test_smooth_gradient_keeps_its_shades():
    ramp = np.tile(np.linspace(40, 200, 160), (20, 1))
    pixels = np.dstack([ramp, ramp, ramp, np.full_like(ramp, 255)]).astype(np.uint8)
    change = np.abs(clean_edges(pixels, 4).astype(int) - pixels)
    assert change.max() <= 8


def test_blurred_thin_line_gets_its_color_back():
    pixels = np.full((40, 40, 4), 255, dtype=np.uint8)
    pixels[::2, 20, :3], pixels[1::2, 20, :3] = 30, 130  # antialiased black line
    pixels[:, 19, :3] = pixels[:, 21, :3] = 215
    result = restore_lines(pixels, pixels[..., 0] < 240, 3)
    assert (result[:, 20, :3] == 30).all()
    assert (result[:, [19, 21], 3] == 0).all()
    assert (result[:, 20, 3] == 255).all()


def test_gray_line_and_wide_gray_area_stay_gray():
    pixels = np.full((40, 40, 4), 255, dtype=np.uint8)
    pixels[:, 5, :3] = 110
    pixels[:, 15:35, :3] = 110
    assert np.array_equal(restore_lines(pixels, pixels[..., 0] < 240, 3), pixels)


def test_half_transparent_edge_becomes_solid_or_empty():
    pixels = np.zeros((20, 20, 4), dtype=np.uint8)
    pixels[:, 10:] = (*RED, 255)
    pixels[:, 9] = (*RED, 100)
    assert set(np.unique(clean_edges(pixels, 3)[..., 3])) == {0, 255}
