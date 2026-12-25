"""Single-color shape -> paths for the center of a round brush.

Large brushes fill the interior; a small brush traces the outline one brush
radius inside the shape for a clean edge rather than a staircase. Where the
brush does not fit, draw one line along the narrow region's center. Join
neighboring lines into one stroke if the connecting path stays within the shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

Point = tuple[int, int]  # x, y
BrushRow = tuple[int, int]  # row offset from center, half-width

_TOLERANCE_PX = 0.8  # a pixel staircase deviates from a straight line by at most 0.71
_MIN_DOT = 0.15  # brush area fraction; smaller remnants do not justify a separate click
_DETAIL_PX = 6  # larger outline brushes round off corners
_KEEP = 0.99  # shape coverage required to use a brush for the outline
_SWITCH_PX = 300  # mouse travel distance equivalent to one size change
_RINGS = 3  # small-brush outline passes before filling with rows
_JOIN_PX = 60  # lifting the brush is faster beyond this distance
_MAX_LINE_PX = 3000  # a paused stroke restarts, so keep its length finite
# Prefer side neighbors: otherwise tracing cuts corners and leaves pixels behind.
_AROUND = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))


@dataclass(frozen=True, slots=True)
class Brush:
    """Brush at one Size slider position (0 is the start, 1 is the end).

    The game uses soft edges, so there are three diameters: core is the solid center,
    px extends to half density, and edge includes the faint fringe.
    """

    position: float
    px: float
    core: float
    edge: float

    def __post_init__(self) -> None:
        if not (0 <= self.position <= 1 and 1 <= self.core <= self.px <= self.edge):
            raise ValueError(f"Invalid brush dimensions: {self}")

    @classmethod
    def hard(cls, px: float, position: float = 0.0) -> Brush:
        """Brush without a soft edge."""
        return cls(position, px, px, px)

    def step(self, overlap: float) -> int:
        """Row spacing rounded down to avoid uneven gaps."""
        return max(1, int(self.core * (1 - overlap) + 1e-6))


def brush_reach(diameter: float) -> int:
    """Integer pixel reach from the brush center."""
    return max(0, math.ceil(diameter / 2) - 1)


def brush_rows(diameter: float) -> list[BrushRow]:
    """Round brush footprint as rows."""
    reach = brush_reach(diameter)
    return [
        (dy, brush_reach(2 * math.sqrt(max(0.0, (diameter / 2) ** 2 - dy * dy))))
        for dy in range(-reach, reach + 1)
    ]


def dilate(mask: np.ndarray, rows: list[BrushRow]) -> np.ndarray:
    """Area painted when the brush center visits every point in mask."""
    result = np.zeros_like(mask)
    for dy, half in rows:
        wide = _widen(mask, half)
        if dy > 0:
            result[dy:] |= wide[:-dy]
        elif dy < 0:
            result[:dy] |= wide[-dy:]
        else:
            result |= wide
    return result


def erode(mask: np.ndarray, rows: list[BrushRow]) -> np.ndarray:
    """Valid brush center locations that keep its entire footprint inside mask."""
    reach = rows[-1][0]
    holes = dilate(np.pad(~mask, reach, constant_values=True), rows)
    height, width = mask.shape
    return ~holes[reach:reach + height, reach:reach + width]


def color_paths(
    target: np.ndarray, allowed: np.ndarray, brushes: tuple[Brush, ...], overlap: float
) -> list[tuple[int, list[Point]]]:
    """Brush index and path pairs that cover target while mostly staying within allowed.

    brushes are ordered smallest to largest. allowed extends beyond target under
    darker colors painted later, preventing skin-colored gaps between colors.
    """
    ys, xs = np.nonzero(target)
    if len(ys) == 0:
        return []
    # Work only near the shape; a brush larger than the shape is not needed.
    side = min(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    usable = [brush for i, brush in enumerate(brushes) if i == 0 or brush.edge <= side]
    margin = brush_reach(max(brush.edge for brush in usable)) + 1
    top, left = max(0, int(ys.min()) - margin), max(0, int(xs.min()) - margin)
    box = np.s_[top:ys.max() + margin + 1, left:xs.max() + margin + 1]
    return [
        (brushes.index(brush), [(x + left, y + top) for x, y in path])
        for brush, path in _brush_layers(target[box], allowed[box], usable, overlap)
    ]


def _brush_layers(
    target: np.ndarray, allowed: np.ndarray, brushes: list[Brush], overlap: float
) -> list[tuple[Brush, list[Point]]]:
    """Fill the interior with large brushes, then trace the outline and small details."""
    detail = _detail_brush(target, allowed, brushes)
    left = target.copy()
    result = []
    sliver = brush_rows(3)
    for i in range(len(brushes) - 1, detail, -1):
        brush = brushes[i]
        solid = brush_rows(brush.core)
        centers = target & erode(allowed, brush_rows(brush.edge))
        # Leave one- or two-pixel strips for the outline.
        bulk = dilate(erode(left, sliver), sliver)
        gain = np.count_nonzero(bulk & dilate(centers, solid))
        if gain * (1 / brushes[i - 1].core - 1 / brush.core) < _SWITCH_PX:
            continue
        outline = _border(centers) & dilate(bulk, solid)
        lines, drawn = _fill(outline, centers, bulk, brush.core, brush.step(overlap))
        result += [(brush, line) for line in join(lines, centers)]
        left &= ~dilate(drawn, solid)

    brush = brushes[detail]
    rows = brush_rows(brush.px)
    centers = target & erode(allowed, rows)
    # A narrow edge strip remains after the large brush; tracing is faster than row filling.
    lines, drawn = _fill(
        _border(centers), centers, left, brush.px, brush.step(overlap), _RINGS if result else 0
    )
    left &= ~dilate(drawn, rows)
    safe = centers
    if left.any():
        # Short fragments remain in corners; _dots handles them.
        narrow = [
            _shorten(path, rows)
            for path in trace(thin(left)) if len(path) > max(1, rows[-1][0])
        ]
        drawn = np.zeros_like(target)
        for path in narrow:
            xs, ys = zip(*path)
            drawn[list(ys), list(xs)] = True
        lines += [simplify(path) for path in narrow]
        lines += _dots(left & ~dilate(drawn, rows), rows)
        safe = centers | drawn
    return result + [(brush, line) for line in join(lines, safe)]


def _detail_brush(target: np.ndarray, allowed: np.ndarray, brushes: list[Brush]) -> int:
    """Largest brush that still preserves every detail of the shape."""
    enough = _KEEP * np.count_nonzero(target)
    best = 0
    for i, brush in enumerate(brushes[1:], start=1):
        rows = brush_rows(brush.px)
        if brush.px > _DETAIL_PX:
            break
        if np.count_nonzero(target & dilate(target & erode(allowed, rows), rows)) < enough:
            break
        best = i
    return best


def _fill(
    outline: np.ndarray, centers: np.ndarray, left: np.ndarray, diameter: float, step: int,
    rings: int = 0,
) -> tuple[list[list[Point]], np.ndarray]:
    """Outline, then up to rings inner outlines, then rows where left is still visible.

    The second return value marks the brush center paths.
    """
    rows = brush_rows(diameter)
    paths = [simplify(path) for path in trace(outline)]
    drawn = outline.copy()
    rest = left & centers & ~dilate(drawn, rows)
    inner = centers
    for _ in range(rings):
        if not rest.any():
            break
        inner = erode(inner, brush_rows(2 * step + 1))
        ring = _border(inner) & dilate(rest, rows)
        paths += [simplify(path) for path in trace(ring)]
        drawn |= ring
        rest &= ~dilate(ring, rows)
    if rest.any():
        # Leave room for the outline: fill_rows stops short of the edges.
        lines = fill_rows(centers & dilate(rest, brush_rows(2 * diameter + 2)), step)
        for path in lines:
            (x0, y), x1 = path[0], path[-1][0]
            drawn[y, x0:x1 + 1] = True
        paths += lines
    return paths, drawn


def join(paths: list[list[Point]], safe: np.ndarray) -> list[list[Point]]:
    """Join lines into one stroke if the connecting path stays within safe."""
    if len(paths) < 2:
        return paths
    ends = np.array([(path[0], path[-1]) for path in paths])
    lengths = [sum(math.dist(a, b) for a, b in pairwise(path)) for path in paths]
    free = np.ones(len(paths), dtype=bool)
    result = []
    for i, path in enumerate(paths):
        if not free[i]:
            continue
        free[i] = False
        line, length = list(path), lengths[i]
        while length < _MAX_LINE_PX and (found := _next_line(line[-1], ends, free, safe)):
            number, reverse = found
            free[number] = False
            line += reversed(paths[number]) if reverse else paths[number]
            length += lengths[number]
        result.append(line)
    return result


def _next_line(
    tail: Point, ends: np.ndarray, free: np.ndarray, safe: np.ndarray
) -> tuple[int, bool] | None:
    """Nearest reachable unused line and whether to draw it backward."""
    distance = np.abs(ends - np.array(tail)).max(axis=2)
    distance[~free] = _JOIN_PX + 1
    for place in np.argsort(distance, axis=None, kind="stable")[:6].tolist():
        number, side = divmod(place, 2)
        if distance[number, side] > _JOIN_PX:
            return None
        if _is_clear(tail, ends[number, side].tolist(), safe):
            return number, side == 1
    return None


def _is_clear(start: Point, end: Point, safe: np.ndarray) -> bool:
    """All points between endpoints are in safe; adjacent pixels can always be joined."""
    count = max(abs(end[0] - start[0]), abs(end[1] - start[1])) + 1
    xs = np.rint(np.linspace(start[0], end[0], count)).astype(int)[1:-1]
    ys = np.rint(np.linspace(start[1], end[1], count)).astype(int)[1:-1]
    return bool(safe[ys, xs].all())


def fill_rows(centers: np.ndarray, step: int) -> list[list[Point]]:
    """Horizontal rows spaced by step; leave the edges for the outline."""
    trim = max(1, step // 2)
    paths: list[list[Point]] = []
    for y in range(step // 2, centers.shape[0], step):
        cuts = np.flatnonzero(np.diff(centers[y].astype(np.int8), prepend=0, append=0))
        for start, end in zip(cuts[::2].tolist(), cuts[1::2].tolist()):
            x0, x1 = start + trim, end - 1 - trim
            if end - start > step and x0 <= x1:
                paths.append([(x0, y), (x1, y)] if x1 > x0 else [(x0, y)])
    return paths


def thin(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide centerline of a shape (Zhang–Suen thinning)."""
    padded = np.pad(mask, 1).astype(np.uint8)
    inner = padded[1:-1, 1:-1]
    changed = True
    while changed:
        changed = False
        for first_pass in (True, False):
            ring = _ring(padded)
            up, right, down, left = ring[0], ring[2], ring[4], ring[6]
            count = sum(ring)
            turns = sum(
                ((a == 0) & (b == 1)).astype(np.uint8)
                for a, b in zip(ring, ring[1:] + ring[:1])
            )
            if first_pass:
                free = (up & right & down == 0) & (right & down & left == 0)
            else:
                free = (up & right & left == 0) & (up & down & left == 0)
            # A limit of 2 would erase two-pixel-wide diagonal lines entirely.
            drop = (inner == 1) & (count >= 3) & (count <= 6) & (turns == 1) & free
            if drop.any():
                inner[drop] = 0
                changed = True
    return inner.astype(bool)


def trace(mask: np.ndarray) -> list[list[Point]]:
    """Collect thin mask lines into chains of neighboring pixels."""
    count = sum(_ring(np.pad(mask, 1).astype(np.uint8)))
    ys, xs = np.nonzero(mask)
    # Start at line endpoints first to avoid splitting lines in half.
    order = np.lexsort((xs, ys, count[ys, xs] != 1))
    points = list(zip(xs.tolist(), ys.tolist()))
    free, used = set(points), set()
    paths = []
    for i in order.tolist():
        start = points[i]
        if start not in free:
            continue
        free.discard(start)
        forward = _walk(start, free)
        path = [*reversed(_walk(start, free)), start, *forward]
        # A pixel left behind by an already traced line does not justify another stroke.
        stray = len(path) <= 2 and any(
            (x + dx, y + dy) in used for x, y in path for dx, dy in _AROUND
        )
        used.update(path)
        if stray:
            continue
        (ax, ay), (bx, by) = path[0], path[-1]
        if len(path) > 3 and max(abs(ax - bx), abs(ay - by)) <= 1:
            path.append(path[0])  # close the outline
        paths.append(path)
    return paths


def simplify(path: list[Point], tolerance: float = _TOLERANCE_PX) -> list[Point]:
    """Keep only polyline vertices (Douglas–Peucker simplification)."""
    points = np.array(path, dtype=np.float64)
    keep = {0, len(path) - 1}
    stack = [(0, len(path) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        span = points[last] - points[first]
        offset = points[first + 1:last] - points[first]
        share = np.clip(offset @ span / max(float(span @ span), 1e-9), 0, 1)
        distance = np.hypot(*(offset - share[:, None] * span).T)
        far = int(distance.argmax())
        if distance[far] > tolerance:
            middle = first + 1 + far
            keep.add(middle)
            stack += [(first, middle), (middle, last)]
    return [path[i] for i in sorted(keep)]


def _widen(mask: np.ndarray, half: int) -> np.ndarray:
    """Expand mask rows by half pixels on both sides."""
    if half == 0:
        return mask
    size = 2 * half + 1
    total = np.cumsum(np.pad(mask, ((0, 0), (half + 1, half))), axis=1, dtype=np.int32)
    return total[:, size:] > total[:, :-size]


def _border(mask: np.ndarray) -> np.ndarray:
    """Boundary pixels of the shape."""
    p = np.pad(mask, 1)
    inside = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inside


def _ring(p: np.ndarray) -> list[np.ndarray]:
    """Eight neighbors of each pixel, clockwise from the top."""
    return [
        p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
        p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2],
    ]


def _walk(start: Point, free: set[Point]) -> list[Point]:
    """Follow neighboring pixels while available and remove them from free."""
    path = []
    (x, y), (went_x, went_y) = start, (0, 0)
    while True:
        steps = [(dx, dy) for dx, dy in _AROUND if (x + dx, y + dy) in free]
        if not steps:
            return path
        # Prefer side neighbors over diagonals and straight movement over turns.
        went_x, went_y = max(
            steps, key=lambda s: (abs(s[0]) + abs(s[1]) == 1, s[0] * went_x + s[1] * went_y)
        )
        x, y = x + went_x, y + went_y
        free.discard((x, y))
        path.append((x, y))


def _shorten(path: list[Point], rows: list[BrushRow]) -> list[Point]:
    """Replace a line no longer than the brush footprint with a dot to keep corners sharp."""
    xs, ys = zip(*path)
    if max(max(xs) - min(xs), max(ys) - min(ys)) > 2 * rows[-1][0]:
        return path
    return [(round((min(xs) + max(xs)) / 2), round((min(ys) + max(ys)) / 2))]


def _dots(left: np.ndarray, rows: list[BrushRow]) -> list[list[Point]]:
    """Dots for patches smaller than the brush but still visible."""
    reach = rows[-1][0]
    enough = _MIN_DOT * sum(2 * half + 1 for _, half in rows)
    left = left.copy()
    dots: list[list[Point]] = []
    for y, x in zip(*(axis.tolist() for axis in np.nonzero(left))):
        if not left[y, x]:
            continue
        x0 = max(0, x - reach)
        window = left[y:y + 2 * reach + 1, x0:x + reach + 1]
        ys, xs = np.nonzero(window)
        if len(xs) >= enough:
            dots.append([(x0 + round(float(xs.mean())), y + round(float(ys.mean())))])
        window[:] = False
    return dots
