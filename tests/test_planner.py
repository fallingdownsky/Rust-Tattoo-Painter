"""Planner tests: placement, background, layers, clipping, estimates, and simulation."""

import math
from itertools import pairwise

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.core.palette import DEFAULT_COLORS, Palette
from src.core.paths import Brush
from src.core.planner import (
    TRAVEL_PX_S, Placement, PlanSettings, Rect, Timings, build_plan, load_image, place_image,
    render_plan,
)

BLACK, DARK_GRAY, LIGHT_GRAY, RED, BLUE = 0, 1, 2, 10, 25
CANVAS = Rect(0, 0, 200, 200)
PALETTE = Palette()


def solid(color, size=(100, 100)):
    return Image.new("RGBA", size, color)


def half_red_half_blue():
    """Red on the left, blue on the right."""
    image = solid(DEFAULT_COLORS[RED])
    image.paste(DEFAULT_COLORS[BLUE], (50, 0, 100, 100))
    return image


def plan_for(image, placement=None, canvas=CANVAS, brush_px=8, **settings):
    """brush_px is a diameter or multiple diameters in ascending order."""
    placement = placement or Placement(100, 100, image.width, image.height)
    sizes = brush_px if isinstance(brush_px, tuple) else (brush_px,)
    settings = PlanSettings(brushes=tuple(Brush.hard(px) for px in sizes), **settings)
    return build_plan(image, placement, canvas, PALETTE, settings)


def color_at(plan, x, y):
    marker = (1, 2, 3)
    pixel = render_plan(plan, PALETTE, marker).getpixel((x, y))
    return None if pixel == marker else DEFAULT_COLORS.index(pixel)


# --- Placement ---

@pytest.mark.parametrize(
    ("angle", "red", "blue"),
    [
        (0, (70, 100), (130, 100)),
        (90, (100, 70), (100, 130)),  # clockwise: the left side moves upward
        (180, (130, 100), (70, 100)),
        (270, (100, 130), (100, 70)),
    ],
)
def test_rotation_is_clockwise(angle, red, blue):
    plan = plan_for(half_red_half_blue(), Placement(100, 100, 100, 100, angle))
    assert color_at(plan, *red) == RED
    assert color_at(plan, *blue) == BLUE


def test_right_angle_keeps_exact_bounds():
    pixels, left, top = place_image(
        solid("black", (100, 40)), Placement(100, 100, 100, 40, 90), CANVAS
    )
    assert (left, top, pixels.shape[1], pixels.shape[0]) == (80, 50, 40, 100)
    assert (pixels[..., 3] == 255).all()


def test_rotation_45_leaves_corners_empty():
    plan = plan_for(solid("black"), Placement(100, 100, 100, 100, 45))
    assert color_at(plan, 100, 40) == BLACK
    assert color_at(plan, 55, 55) is None


def test_stretch_changes_only_requested_axis():
    pixels, left, top = place_image(
        solid("black", (50, 50)), Placement(100, 100, 160, 40), CANVAS
    )
    assert (left, top, pixels.shape[1], pixels.shape[0]) == (20, 80, 160, 40)


# --- Background ---

def test_white_background_is_skipped():
    assert plan_for(solid((255, 255, 255))).strokes == ()


def test_light_gray_is_kept_and_threshold_is_configurable():
    image = solid((239, 239, 239))
    assert {s.color for s in plan_for(image).strokes} == {LIGHT_GRAY}
    assert plan_for(image, white_threshold=230).strokes == ()


def test_bright_yellow_is_not_background():
    assert plan_for(solid((255, 255, 0))).strokes


def test_transparent_pixels_are_skipped():
    image = solid((0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (0, 0, 50, 100))
    plan = plan_for(image)
    assert color_at(plan, 70, 100) == BLACK
    assert max(x for s in plan.strokes for x, _ in s.points) < 100


# --- Layers ---

def test_layers_go_light_to_dark():
    image = solid((255, 255, 255), (150, 90))
    draw = ImageDraw.Draw(image)
    for row, index in enumerate((BLACK, LIGHT_GRAY, RED)):
        draw.rectangle((0, row * 30, 40, row * 30 + 29), fill=DEFAULT_COLORS[index])
        draw.rectangle((60, row * 30, 149, row * 30 + 29), fill=DEFAULT_COLORS[index])
    strokes = plan_for(image).strokes

    layers = list(dict.fromkeys(s.color for s in strokes))
    assert layers == [LIGHT_GRAY, RED, BLACK]
    # Each color is selected in the palette exactly once.
    assert sum(a.color != b.color for a, b in zip(strokes, strokes[1:])) == 2


def test_next_stroke_starts_nearby():
    """Sorting strokes by length used to make the mouse jump across the image."""
    image = solid((255, 255, 255), (180, 180))
    draw = ImageDraw.Draw(image)
    for x in range(10, 170, 30):
        for y in range(10, 170, 30):
            draw.rectangle((x, y, x + 8 + (x + y) % 7, y + 12), fill="black")
    plan = plan_for(image)
    assert len(plan.strokes) >= 36
    assert plan.travel / (len(plan.strokes) - 1) < 45


# --- Brush and canvas ---

@pytest.mark.parametrize(("brush", "step"), [(4, 3), (8, 6), (10, 8), (13, 10), (20, 16)])
def test_rows_are_evenly_spaced(brush, step):
    strokes = plan_for(solid("black", (150, 150)), brush_px=brush).strokes
    edge = min(x for s in strokes for x, _ in s.points)  # outline starts left of the fill rows
    rows = {
        a[1] for s in strokes for a, b in pairwise(s.points)
        if a[1] == b[1] and a[0] != b[0] and min(a[0], b[0]) > edge
    }
    assert set(np.diff(sorted(rows)).tolist()) == {step}


def test_overlap_is_configurable():
    def path(overlap):
        return sum(s.length for s in plan_for(solid("black"), overlap=overlap).strokes)

    assert path(0.75) > 2 * path(0.25)


def test_large_area_takes_few_strokes_of_different_sizes():
    image = solid("black", (150, 150))
    single, several = plan_for(image, brush_px=3), plan_for(image, brush_px=(3, 6, 20))
    assert several.size_count == 2
    assert len(several.strokes) < 10
    assert sum(s.length for s in several.strokes) < 0.5 * sum(s.length for s in single.strokes)
    # Large brush first, then small: its outline is more accurate.
    sizes = [s.brush for s in several.strokes]
    assert sizes == sorted(sizes, reverse=True)
    inner = np.asarray(render_plan(several, PALETTE))[26:174, 26:174]
    assert (inner == DEFAULT_COLORS[BLACK]).all()


def test_brushes_must_grow():
    with pytest.raises(ValueError):
        plan_for(solid("black"), brush_px=(8, 4))


@pytest.mark.parametrize("brush", [3, 5, 8, 12, 20])
def test_filled_area_has_no_gaps(brush):
    image = np.asarray(render_plan(plan_for(solid("black"), brush_px=brush), PALETTE))
    inner = image[60:140, 60:140]
    assert (inner == DEFAULT_COLORS[BLACK]).all()


@pytest.mark.parametrize("canvas", [Rect(40, 30, 160, 140), Rect(-900, -200, -780, -90)])
@pytest.mark.parametrize("brush", [1, 7, 20])
def test_brush_never_leaves_canvas(canvas, brush):
    center_x = (canvas.left + canvas.right) / 2
    center_y = (canvas.top + canvas.bottom) / 2
    plan = plan_for(
        solid("black"), Placement(center_x, center_y, 500, 500, 30), canvas, brush_px=brush
    )
    assert plan.strokes
    reach = brush / 2 - 1
    for x, y in (point for s in plan.strokes for point in s.points):
        assert canvas.left + reach <= x <= canvas.right - 1 - reach
        assert canvas.top + reach <= y <= canvas.bottom - 1 - reach


def test_partly_outside_picture_is_cut_not_moved():
    plan = plan_for(half_red_half_blue(), Placement(0, 100, 100, 100))
    assert {s.color for s in plan.strokes} == {BLUE}


def test_picture_outside_canvas_gives_empty_plan():
    plan = plan_for(solid("black"), Placement(900, 900, 100, 100))
    assert plan.strokes == ()
    assert plan.estimate_seconds(Timings()) == 0


def test_brush_larger_than_canvas_is_rejected():
    with pytest.raises(ValueError):
        plan_for(solid("black"), canvas=Rect(0, 0, 10, 10), brush_px=11)


# --- Thin lines and fringe ---

@pytest.mark.parametrize("box", [(0, 48, 99, 50), (48, 0, 50, 99)])
def test_line_thinner_than_brush_survives(box):
    image = solid((255, 255, 255))
    ImageDraw.Draw(image).rectangle(box, fill="black")
    plan = plan_for(image, brush_px=8)
    x, y = 50 + (box[0] + box[2]) // 2, 50 + (box[1] + box[3]) // 2
    assert color_at(plan, x, y) == BLACK


@pytest.mark.parametrize("shift", [0, 0.25, 0.5, 0.75])
def test_hairline_in_large_picture_stays_black_and_whole(shift):
    """Lines thinner than a screen pixel used to become gray dashes."""
    image = solid((255, 255, 255), (1000, 1000))
    ImageDraw.Draw(image).rectangle((499, 100, 501, 900), fill="black")
    plan = plan_for(image, Placement(100 + shift, 100, 200, 200), brush_px=3)
    assert {s.color for s in plan.strokes} == {BLACK}
    assert len(plan.strokes) == 1
    assert plan.strokes[0].length > 150


@pytest.mark.parametrize("brush", [1, 3, 8])
def test_enlarged_black_line_has_no_gray_border(brush):
    """With a thin brush, enlarged image fringes used to become part of the artwork."""
    image = solid((255, 255, 255), (60, 60))
    draw = ImageDraw.Draw(image)
    draw.line((10, 5, 10, 55), fill="black", width=2)
    draw.line((20, 5, 50, 55), fill="black", width=2)
    plan = plan_for(image, Placement(100, 100, 180, 180), brush_px=brush)
    black = sum(s.length for s in plan.strokes if s.color == BLACK)
    assert black > 0.95 * sum(s.length for s in plan.strokes)


def test_antialiasing_fringe_is_removed_but_thin_line_on_fill_is_kept():
    image = solid((255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 0, 80, 99), fill=DEFAULT_COLORS[DARK_GRAY])
    draw.rectangle((22, 0, 78, 99), fill="black")
    draw.rectangle((49, 0, 50, 99), fill=DEFAULT_COLORS[RED])
    assert {s.color for s in plan_for(image).strokes} == {BLACK, RED}
    assert DARK_GRAY in {s.color for s in plan_for(image, remove_fringe=False).strokes}


@pytest.mark.parametrize("brush", [6, 10])
def test_no_skin_shows_between_colors(brush):
    image = half_red_half_blue()
    ImageDraw.Draw(image).ellipse((20, 20, 80, 80), fill="black")
    plan = plan_for(image, brush_px=brush)
    marker = (1, 2, 3)
    inner = np.asarray(render_plan(plan, PALETTE, marker))[60:140, 60:140]
    assert not (inner == marker).all(axis=2).any()


# --- Limit and time ---

def test_stroke_limit_warning():
    plan = plan_for(solid("black"))
    count = len(plan.strokes)
    assert not plan.exceeds()
    assert not plan.exceeds(count)
    assert plan.exceeds(count - 1)


def test_time_estimate_counts_every_delay():
    plan = plan_for(half_red_half_blue())
    timings = Timings(
        color_ms=1000, size_ms=500, press_ms=10, release_ms=20, gap_ms=30, speed_px_s=100,
        corner_ms=50,
    )
    pixels = sum(s.length for s in plan.strokes)
    press, click = 0.06, 0.11  # panel clicks are held for at least 80 ms
    expected = 0.5 + click + 2 * (1.0 + click) + len(plan.strokes) * press + pixels / 100
    expected += 0.05 * sum(len(s.points) - 2 for s in plan.strokes if len(s.points) > 2)
    expected += sum(
        math.dist(a.points[-1], b.points[0]) for a, b in pairwise(plan.strokes)
        if a.color == b.color
    ) / TRAVEL_PX_S
    assert plan.estimate_seconds(timings) == pytest.approx(expected)


# --- Files and dithering ---

@pytest.mark.parametrize("extension", ["png", "jpg", "webp"])
def test_supported_formats_load_as_rgba(tmp_path, extension):
    path = tmp_path / f"image.{extension}"
    Image.new("RGB", (10, 6), "red").save(path)
    image = load_image(path)
    assert (image.mode, image.size) == ("RGBA", (10, 6))


def test_dither_reaches_the_plan():
    image = solid((142, 146, 148))
    assert len({s.color for s in plan_for(image).strokes}) == 1
    assert len({s.color for s in plan_for(image, dither=True).strokes}) > 1
