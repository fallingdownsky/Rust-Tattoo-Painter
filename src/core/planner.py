"""Convert an image into strokes in screen pixels.

Pipeline: placement -> quantization -> outlines and fill (paths.py) -> route (route.py).
Colors (map_colors) are brush-independent, so changing brushes only rebuilds strokes.
This module does not call Windows or click anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import groupby, pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from src.core.edges import clean_edges, restore_lines
from src.core.palette import RGB, SKIP, Palette
from src.core.paths import Brush, Point, brush_reach, brush_rows, color_paths, dilate
from src.core.route import shortest_route

DEFAULT_STROKE_LIMIT = 3000
SKIN: RGB = (222, 178, 148)
TRAVEL_PX_S = 3000  # mouse speed between strokes with the button released

_MAX_PIXELS = 4_000_000  # memory limit for the enlarged copy
_MIN_SHARE = 0.2  # minimum pixel coverage needed to preserve a line
_MIN_CLICK_MS = 80  # shorter panel clicks may be missed at low frame rates

Run = tuple[int, int, int]  # color, start, end (exclusive)


@dataclass(frozen=True, slots=True)
class Rect:
    """Screen rectangle; right and bottom are exclusive. Negative x and y are valid."""

    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self) -> None:
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError("Empty area: check the corners")

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom


@dataclass(frozen=True, slots=True)
class Placement:
    """Image placement: center, size before rotation, clockwise angle."""

    center_x: float
    center_y: float
    width: float
    height: float
    angle: float = 0.0

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("Image dimensions must be at least 1 px")


@dataclass(frozen=True, slots=True)
class PlanSettings:
    brushes: tuple[Brush, ...] = (Brush.hard(8.0),)  # smallest to largest
    overlap: float = 0.2  # relative to the solid brush core
    white_threshold: int = 240
    alpha_threshold: int = 128
    dither: bool = False
    # Dithering: minimum artwork coverage required to paint a cell.
    min_coverage: float = 0.3
    # Remove compression noise and antialiased fringe (white -> gray -> black).
    remove_fringe: bool = True

    def __post_init__(self) -> None:
        if not self.brushes or list(self.brushes) != sorted(self.brushes, key=lambda b: b.px):
            raise ValueError("Brushes must be ordered smallest to largest")
        if not 0 <= self.overlap < 1:
            raise ValueError("Overlap must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Timings:
    """Delays in ms and drawing speed in px/s."""

    color_ms: float = 150
    size_ms: float = 200
    press_ms: float = 40
    release_ms: float = 40
    gap_ms: float = 60
    speed_px_s: float = 800
    # The game reads the mouse once per frame; without a pause, it cuts corners.
    corner_ms: float = 25

    @property
    def click_ms(self) -> float:
        """Button hold time when selecting a color or slider position."""
        return max(_MIN_CLICK_MS, self.press_ms + self.release_ms)


TIMING_PRESETS: dict[str, Timings] = {
    "Fast": Timings(80, 120, 20, 20, 30, 1400, 17),
    "Normal": Timings(),
    "Slow": Timings(250, 300, 60, 60, 100, 500, 40),
}


@dataclass(frozen=True, slots=True)
class Stroke:
    """Continuous polyline stroke. One vertex represents a dot."""

    color: int
    points: tuple[Point, ...]
    brush: int = 0  # index in Plan.brushes

    @property
    def length(self) -> float:
        return sum(math.dist(a, b) for a, b in pairwise(self.points))

    @property
    def corners(self) -> int:
        """Number of turns in the line."""
        return max(0, len(self.points) - 2)


@dataclass(frozen=True, slots=True)
class Plan:
    strokes: tuple[Stroke, ...]
    canvas: Rect
    brushes: tuple[Brush, ...]

    @property
    def color_count(self) -> int:
        return len({stroke.color for stroke in self.strokes})

    @property
    def size_count(self) -> int:
        """Number of distinct brush sizes needed for the artwork."""
        return len({stroke.brush for stroke in self.strokes})

    @property
    def travel(self) -> float:
        """Mouse travel between strokes of the same color and size, in px."""
        return sum(
            math.dist(a.points[-1], b.points[0]) for a, b in pairwise(self.strokes)
            if (a.color, a.brush) == (b.color, b.brush)
        )

    def exceeds(self, limit: int = DEFAULT_STROKE_LIMIT) -> bool:
        return len(self.strokes) > limit

    def estimate_seconds(self, timings: Timings) -> float:
        if not self.strokes:
            return 0.0
        sizes = sum(1 for _ in groupby(self.strokes, key=lambda s: s.brush))
        colors = sum(1 for _ in groupby(self.strokes, key=lambda s: s.color))
        click = timings.gap_ms + timings.click_ms
        waits = sizes * (timings.size_ms + click) + colors * (timings.color_ms + click)
        waits += len(self.strokes) * (timings.gap_ms + timings.press_ms + timings.release_ms)
        waits += sum(s.corners for s in self.strokes) * timings.corner_ms
        drawing = sum(s.length for s in self.strokes) / timings.speed_px_s
        return waits / 1000 + drawing + self.travel / TRAVEL_PX_S


@dataclass(frozen=True, slots=True, eq=False)
class ColorMap:
    """Artwork pixel colors (SKIP means unpainted) and their top-left screen position."""

    indices: np.ndarray
    left: int
    top: int


def load_image(path: str | Path) -> Image.Image:
    """Open PNG/JPG/WebP with EXIF rotation applied."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGBA")


def build_plan(
    image: Image.Image,
    placement: Placement,
    canvas: Rect,
    palette: Palette,
    settings: PlanSettings = PlanSettings(),
) -> Plan:
    colors = map_colors(image, placement, canvas, palette, settings)
    return plan_strokes(colors, canvas, palette, settings)


def map_colors(
    image: Image.Image,
    placement: Placement,
    canvas: Rect,
    palette: Palette,
    settings: PlanSettings = PlanSettings(),
) -> ColorMap | None:
    """Artwork on the canvas in palette colors; None if it misses the canvas."""
    placed = place_detailed(image, placement, canvas, settings)
    if placed is None:
        return None
    pixels, left, top = placed
    # Blur width depends on image enlargement, not brush size.
    blur = max(placement.width / image.width, placement.height / image.height)
    radius = min(6, max(3, math.ceil(1.5 * blur)))
    if settings.remove_fringe:
        pixels = clean_edges(pixels, radius)
        pixels = restore_lines(pixels, paint_mask(pixels, settings), radius)
    return ColorMap(_color_map(pixels, palette, settings, radius), left, top)


def plan_strokes(
    colors: ColorMap | None, canvas: Rect, palette: Palette, settings: PlanSettings
) -> Plan:
    if settings.brushes[0].px > min(canvas.width, canvas.height):
        raise ValueError("The brush is larger than the image. Enlarge the image or zoom the camera in")
    if colors is None:
        return Plan((), canvas, settings.brushes)
    indices = colors.indices

    def on_canvas(x: int, y: int, reach: int) -> Point:
        return (
            min(max(colors.left + x, canvas.left + reach), canvas.right - 1 - reach),
            min(max(colors.top + y, canvas.top + reach), canvas.bottom - 1 - reach),
        )

    strokes: list[Stroke] = []
    allowed = indices != SKIP  # this color and colors painted later
    for color in palette.light_to_dark():
        target = indices == color
        if not target.any():
            continue
        lines: dict[int, list[tuple[Point, ...]]] = {}
        for brush, path in color_paths(target, allowed, settings.brushes, settings.overlap):
            reach = brush_reach(settings.brushes[brush].px)
            lines.setdefault(brush, []).append(tuple(on_canvas(x, y, reach) for x, y in path))
        # Use large brushes first so the outline is painted last.
        for brush in sorted(lines, reverse=True):
            for number, backwards in shortest_route(lines[brush], (canvas.left, canvas.top)):
                points = lines[brush][number]
                strokes.append(Stroke(color, points[::-1] if backwards else points, brush))
        allowed &= ~target
    return Plan(tuple(strokes), canvas, settings.brushes)


def place_image(
    image: Image.Image, placement: Placement, canvas: Rect
) -> tuple[np.ndarray, int, int] | None:
    """RGBA pixels of the visible canvas region and its top-left screen position."""
    cos = math.cos(math.radians(placement.angle))
    sin = math.sin(math.radians(placement.angle))
    half_w = (abs(cos) * placement.width + abs(sin) * placement.height) / 2
    half_h = (abs(sin) * placement.width + abs(cos) * placement.height) / 2
    # Rounding cancels cos(90°) error, which could otherwise add an extra pixel row.
    left = max(canvas.left, math.floor(round(placement.center_x - half_w, 6)))
    top = max(canvas.top, math.floor(round(placement.center_y - half_h, 6)))
    right = min(canvas.right, math.ceil(round(placement.center_x + half_w, 6)))
    bottom = min(canvas.bottom, math.ceil(round(placement.center_y + half_h, 6)))
    if right <= left or bottom <= top:
        return None

    # Downsample with antialiasing first; the transform handles enlargement.
    source = image.convert("RGBA")
    size = (
        min(source.width, max(1, round(placement.width))),
        min(source.height, max(1, round(placement.height))),
    )
    if size != source.size:
        source = source.resize(size, Image.Resampling.BOX)

    scale_x = source.width / placement.width
    scale_y = source.height / placement.height
    dx, dy = left - placement.center_x, top - placement.center_y
    matrix = (
        cos * scale_x, sin * scale_x,
        (cos * dx + sin * dy) * scale_x + source.width / 2,
        -sin * scale_y, cos * scale_y,
        (-sin * dx + cos * dy) * scale_y + source.height / 2,
    )
    result = source.transform(
        (right - left, bottom - top), Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR
    )
    return np.asarray(result), left, top


def place_detailed(
    image: Image.Image, placement: Placement, canvas: Rect, settings: PlanSettings
) -> tuple[np.ndarray, int, int] | None:
    """Like place_image, but preserve the color of lines thinner than one pixel.

    Simple downsampling turns a black hairline on white gray. Instead, render
    at a larger scale and reduce to screen pixels without blending in the background.
    """
    shrink = min(image.width / placement.width, image.height / placement.height)
    limit = math.sqrt(_MAX_PIXELS / (canvas.width * canvas.height))
    zoom = max(1, min(5, int(shrink), int(limit)))
    placed = place_image(
        image,
        Placement(
            placement.center_x * zoom, placement.center_y * zoom,
            placement.width * zoom, placement.height * zoom, placement.angle,
        ),
        Rect(canvas.left * zoom, canvas.top * zoom, canvas.right * zoom, canvas.bottom * zoom),
    )
    if placed is None or zoom == 1:
        return placed

    pixels, left, top = placed
    # Pad with transparency to align to whole screen pixels.
    before_x, before_y = left % zoom, top % zoom
    after_x = -(left + pixels.shape[1]) % zoom
    after_y = -(top + pixels.shape[0]) % zoom
    pixels = np.pad(pixels, ((before_y, after_y), (before_x, after_x), (0, 0)))
    return _shrink(pixels, zoom, settings), (left - before_x) // zoom, (top - before_y) // zoom


def _shrink(pixels: np.ndarray, zoom: int, settings: PlanSettings) -> np.ndarray:
    """zoom×zoom squares -> one pixel: artwork color without white background blending."""
    height, width = pixels.shape[0] // zoom, pixels.shape[1] // zoom
    paint = paint_mask(pixels, settings)
    colors = pixels[..., :3].astype(np.float32)
    # Pixels farther from white contain less background and carry more weight.
    weight = np.where(paint, 256 - colors.min(axis=2), 0)

    def cells(values: np.ndarray) -> np.ndarray:
        return values.reshape(height, zoom, width, zoom)

    total = cells(weight).sum(axis=(1, 3))
    peak = np.pad(cells(weight).max(axis=(1, 3)), 1)
    # Compare with the densest neighbor so a pale fringe is not treated as artwork.
    peak = np.max([
        peak[dy:dy + height, dx:dx + width] for dy in range(3) for dx in range(3)
    ], axis=0)
    solid = cells(paint).all(axis=(1, 3))
    keep = (total > 0) & (solid | (total >= _MIN_SHARE * zoom * zoom * peak))

    result = np.zeros((height, width, 4), dtype=np.uint8)
    for channel in range(3):
        mean = cells(colors[..., channel] * weight).sum(axis=(1, 3)) / np.maximum(total, 1)
        result[..., channel] = np.rint(mean)
    result[..., 3] = np.where(keep, 255, 0)
    return result


def paint_mask(pixels: np.ndarray, settings: PlanSettings) -> np.ndarray:
    """True for pixels that are neither transparent nor white background."""
    opaque = pixels[..., 3] >= settings.alpha_threshold
    white = pixels[..., :3].min(axis=2) >= settings.white_threshold
    return opaque & ~white


def find_runs(row: np.ndarray) -> list[Run]:
    """Runs of the same color, including skipped pixels."""
    cuts = np.flatnonzero(np.diff(row)) + 1
    bounds = [0, *cuts.tolist(), len(row)]
    return [(int(row[a]), a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def remove_fringe(runs: list[Run], lightness: np.ndarray, max_length: float) -> list[Run]:
    """Merge a short transition run into its nearest neighbor by lightness.

    A transition is lighter than one neighbor and darker than the other. Thin
    lines do not qualify: both neighbors are either lighter or darker.
    """
    def light(run: Run) -> float:
        return 1.0 if run[0] == SKIP else float(lightness[run[0]])

    if not runs:
        return []
    end = runs[-1][2]
    # Empty runs at the edges stand in for background outside the image.
    result = [(SKIP, 0, 0), *runs, (SKIP, end, end)]
    i = 1
    while i < len(result) - 1:
        before, run, after = result[i - 1:i + 2]
        a, value, b = light(before), light(run), light(after)
        if run[2] - run[1] <= max_length and min(a, b) < value < max(a, b):
            if abs(a - value) <= abs(b - value):
                result[i - 1] = (before[0], before[1], run[2])
            else:
                result[i + 1] = (after[0], run[1], after[2])
            del result[i]
            i = max(1, i - 1)
        else:
            i += 1
    return [run for run in result if run[2] > run[1]]


def render_plan(plan: Plan, palette: Palette, background: RGB = SKIN) -> Image.Image:
    """Render the plan with a round hard brush to approximate the in-game canvas."""
    canvas = plan.canvas
    pixels = np.full((canvas.height, canvas.width, 3), background, dtype=np.uint8)
    for (color, brush), strokes in groupby(plan.strokes, key=lambda s: (s.color, s.brush)):
        rows = brush_rows(plan.brushes[brush].px)
        centers = np.zeros((canvas.height, canvas.width), dtype=bool)
        for stroke in strokes:
            x, y = stroke.points[0]
            centers[y - canvas.top, x - canvas.left] = True
            for (x0, y0), (x1, y1) in pairwise(stroke.points):
                count = max(abs(x1 - x0), abs(y1 - y0)) + 1
                xs = np.rint(np.linspace(x0, x1, count)).astype(int) - canvas.left
                ys = np.rint(np.linspace(y0, y1, count)).astype(int) - canvas.top
                centers[ys, xs] = True
        pixels[dilate(centers, rows)] = palette.colors[color]
    return Image.fromarray(pixels)


def _color_map(
    pixels: np.ndarray, palette: Palette, settings: PlanSettings, radius: int
) -> np.ndarray:
    """Color index of each canvas pixel, or SKIP."""
    paint = paint_mask(pixels, settings)
    if settings.dither:
        return _dither_cells(pixels, paint, palette, settings)
    indices = palette.quantize(pixels[..., :3], paint)
    if settings.remove_fringe:
        for lines in (indices, indices.T):  # rows, then columns of the same map
            _clean_lines(lines, palette.lightness, radius)
        indices = remove_specks(indices, 2 * radius)
    return indices


def _clean_lines(lines: np.ndarray, lightness: np.ndarray, max_length: float) -> None:
    for line in lines:
        runs = find_runs(line)
        if len(runs) > 1:
            for color, start, end in remove_fringe(runs, lightness, max_length):
                line[start:end] = color


def remove_specks(indices: np.ndarray, diameter: float) -> np.ndarray:
    """Replace isolated pixels with the most common surrounding color.

    Preserve one-pixel-wide lines: their pixel count in the window exceeds the limit.
    """
    size = min(9, max(5, 2 * brush_reach(diameter) + 1))
    # SKIP (-1) becomes 255, which is not a palette index.
    common = Image.fromarray((indices & 255).astype(np.uint8)).filter(ImageFilter.ModeFilter(size))
    common = np.asarray(common).astype(np.int16)
    common[common == 255] = SKIP
    same = np.zeros(indices.shape, dtype=np.int32)
    for color in np.unique(indices):
        mask = indices == color
        same[mask] = _count_around(mask, size)[mask]
    return np.where(same <= size // 2, common, indices)


def _count_around(mask: np.ndarray, size: int) -> np.ndarray:
    """Count marked pixels in a size×size square around each pixel."""
    half = size // 2
    total = np.pad(mask, (half + 1, half)).cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
    return total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]


def _dither_cells(
    pixels: np.ndarray, paint: np.ndarray, palette: Palette, settings: PlanSettings
) -> np.ndarray:
    """Dither in cells slightly smaller than the brush; finer detail cannot be painted."""
    size = max(4, round(settings.brushes[0].px * 0.75))
    y_starts, x_starts = (np.arange(0, side, size) for side in paint.shape)
    heights = np.diff(y_starts, append=paint.shape[0])
    widths = np.diff(x_starts, append=paint.shape[1])

    def cell_sum(values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(np.add.reduceat(values, y_starts, axis=0), x_starts, axis=1)

    count = cell_sum(paint.astype(np.float64))
    total = cell_sum(pixels[..., :3] * paint[..., None].astype(np.float64))
    mean = total / np.maximum(count, 1)[..., None]
    enough = settings.min_coverage * np.outer(heights, widths)
    cells = palette.quantize(mean, (count > 0) & (count >= enough), dither=True)
    return np.repeat(np.repeat(cells, heights, axis=0), widths, axis=1)
