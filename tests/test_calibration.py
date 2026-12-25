"""Calibration, settings, and coordinate conversion tests. No Windows required."""

import pytest
from PIL import Image, ImageDraw

from src.config import Config, ConfigError, load_config, save_config
from src.core import calibration as cal
from src.core.palette import DEFAULT_COLORS
from src.core.paths import Brush
from src.core.planner import Rect, Timings
from src.core.win32_input import to_absolute


def calibrated(**changes):
    values = dict(
        palette_first=(900, 200), palette_last=(990, 410), canvas=Rect(100, 100, 700, 700),
        slider_start=(900, 100), slider_end=(1000, 100),
    )
    return Config(**(values | changes))


# --- Palette ---

def test_palette_cells_go_row_by_row():
    cells = cal.palette_cells((900, 200), (990, 410))
    assert len(cells) == 32
    assert cells[0] == (900, 200) and cells[3] == (990, 200)
    assert cells[4] == (900, 230) and cells[-1] == (990, 410)


@pytest.mark.parametrize("last", [(900, 200), (800, 100), (905, 410)])
def test_wrong_palette_points_are_rejected(last):
    with pytest.raises(cal.CalibrationError):
        cal.palette_cells((900, 200), last)


def test_colors_are_sampled_on_monitor_with_negative_coordinates():
    cells = cal.palette_cells((-500, -300), (-410, -90))
    area = cal.palette_area(cells)
    image = Image.new("RGB", (area.width, area.height), "gray")
    draw = ImageDraw.Draw(image)
    for (x, y), color in zip(cells, DEFAULT_COLORS):
        x, y = x - area.left, y - area.top
        draw.rectangle((x - 12, y - 12, x + 12, y + 12), fill=color, outline="white")
        draw.point((x, y), "white")  # one highlight must not change the sampled color
    colors = cal.sample_colors(image, area, cells)
    assert colors == list(DEFAULT_COLORS)
    assert cal.palette_problem(colors) is None


def test_palette_problem_is_explained():
    assert "identical" in cal.palette_problem([(10, 10, 10)] * 32)
    assert "differ" in cal.palette_problem([(255 - r, 255 - g, 255 - b)
                                                for r, g, b in DEFAULT_COLORS])


def editor_palette(selected=None):
    """In-game palette at 1920×1080: a 3 px border around the selected color."""
    cells = cal.palette_cells((1540, 487), (1861, 825))  # user points, not cell centers
    area = cal.palette_area(cells)
    image = Image.new("RGB", (area.width, area.height), (20, 20, 11))
    draw = ImageDraw.Draw(image)
    for index, color in enumerate(DEFAULT_COLORS):
        x, y = 1560 + 96 * (index % 4) - area.left, 493 + 48 * (index // 4) - area.top
        draw.rectangle((x - 46, y - 22, x + 46, y + 22), fill=color)
    if selected is not None:
        x, y = 1560 + 96 * (selected % 4) - area.left, 493 + 48 * (selected // 4) - area.top
        draw.rectangle((x - 49, y - 25, x + 49, y + 25), outline="white", width=3)
    return image, area, cells


@pytest.mark.parametrize("selected", range(32))
def test_selected_color_is_seen_by_its_frame(selected):
    assert cal.selected_cell(*editor_palette(selected)) == selected


def test_no_frame_gives_no_answer():
    assert cal.selected_cell(*editor_palette()) is None


# --- Zones ---

def test_only_canvas_cells_and_slider_are_allowed():
    layout = cal.Layout.from_config(calibrated(), positions=[0, 0.5])
    assert layout.zone_at(100, 100) == "canvas"
    assert layout.zone_at(700, 700) is None
    assert layout.zone_at(930, 200) == "palette"
    assert layout.zone_at(950, 100) == "slider"
    assert layout.zone_at(945, 215) is None


def test_overlapping_canvas_and_palette_are_rejected():
    with pytest.raises(cal.CalibrationError, match="overlaps"):
        cal.Layout.from_config(calibrated(canvas=Rect(100, 100, 950, 700)))


def test_missing_calibration_is_listed():
    with pytest.raises(cal.CalibrationError, match='"Color", "Size", image placement'):
        cal.Layout.from_config(Config())


def test_canvas_corners_work_in_any_order():
    expected = Rect(10, 20, 211, 321)
    assert cal.canvas_from_corners((10, 20), (210, 320)) == expected
    assert cal.canvas_from_corners((210, 20), (10, 320)) == expected
    with pytest.raises(cal.CalibrationError):
        cal.canvas_from_corners((10, 20), (15, 320))


# --- Image placement ---

WINDOW = Rect(0, 0, 1000, 1000)


def test_free_place_is_not_changed():
    wanted = Rect(200, 300, 500, 600)
    assert cal.paint_area(calibrated(), wanted, WINDOW) == wanted


def test_place_is_cut_at_panel_top_buttons_and_window():
    area = cal.paint_area(calibrated(), Rect(-50, 0, 2000, 2000), WINDOW)
    assert area == Rect(0, 120, 885, 1000)
    cal.Layout.from_config(calibrated(), area)
    assert cal.paint_area(calibrated(), Rect(10, 0, 50, 50), WINDOW, top_buttons=False).top == 0


@pytest.mark.parametrize("wanted", [Rect(890, 850, 990, 950), Rect(100, 10, 200, 100)])
def test_place_over_buttons_is_rejected(wanted):
    with pytest.raises(cal.CalibrationError, match="Cannot paint here"):
        cal.paint_area(calibrated(), wanted, WINDOW)


# --- Settings ---

def test_config_survives_saving(tmp_path):
    path = tmp_path / "config.json"
    config = calibrated(timings=Timings(color_ms=99), brushes=[Brush(0.4, 4, 3, 6)])
    save_config(config, path)
    assert load_config(path) == config
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_missing_file_gives_defaults(tmp_path):
    assert load_config(tmp_path / "none.json") == Config()


@pytest.mark.parametrize("text", [
    "{", "[1]", '{"canvas": {"left": 1}}', '{"palette_first": [1]}',
    '{"palette_colors": [[1, 2, 3]]}', '{"timings": {"speed_px_s": 0}}',
    '{"timings": {"gap_ms": -1}}', '{"brushes": [{"px": 4}]}',
    '{"brushes": [{"position": 2, "px": 4, "core": 3, "edge": 6}]}',
])
def test_broken_config_is_reported(tmp_path, text):
    path = tmp_path / "config.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_unknown_keys_are_ignored(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"from_future": 1, "white_threshold": 200}', encoding="utf-8")
    assert load_config(path).white_threshold == 200


# --- SendInput coordinates ---

@pytest.mark.parametrize("desk", [
    Rect(0, 0, 1920, 1080), Rect(-2560, -300, 1920, 1440), Rect(0, 0, 7680, 2160),
])
def test_every_pixel_survives_conversion(desk):
    # Windows divides by 65536 or 65535 depending on the version; either is valid.
    for divisor in (65535, 65536):
        assert all(to_absolute(x, desk.top, desk)[0] * desk.width // divisor + desk.left == x
                   for x in range(desk.left, desk.right))
        assert all(to_absolute(desk.left, y, desk)[1] * desk.height // divisor + desk.top == y
                   for y in range(desk.top, desk.bottom))
