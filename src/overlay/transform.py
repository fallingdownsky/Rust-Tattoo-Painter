"""Image movement, scaling, and rotation: calculations only, no Windows calls.

A handle is a frame point (u, v): u = -1, 0, 1 means left, center, right; v runs top to bottom.
"""

from __future__ import annotations

import math
from dataclasses import replace

from src.core.planner import Placement, Rect

MIN_SIDE, MAX_SIDE = 8, 3000
MIN_OPACITY, MAX_OPACITY = 0.15, 0.90
_ZOOM_STEP = 1.05  # scale factor for one wheel notch

Handle = tuple[int, int]
HANDLES: tuple[Handle, ...] = tuple((u, v) for v in (-1, 0, 1) for u in (-1, 0, 1) if u or v)
MOVE, TURN = "move", "turn"
KNOB_PX = 28  # rotation knob offset above the frame
_GRAB_PX = 11  # maximum distance for grabbing a handle
_SNAP = 15  # degrees


def fit(size: tuple[int, int], canvas: Rect, share: float = 0.9) -> Placement:
    """Center the image and fit it entirely inside the canvas."""
    scale = share * min(canvas.width / size[0], canvas.height / size[1])
    return Placement(
        (canvas.left + canvas.right) / 2, (canvas.top + canvas.bottom) / 2,
        max(1.0, size[0] * scale), max(1.0, size[1] * scale),
    )


def move(placement: Placement, dx: float, dy: float) -> Placement:
    return replace(
        placement, center_x=placement.center_x + dx, center_y=placement.center_y + dy
    )


def zoom(placement: Placement, notches: float, axis: str = "both", lock: bool = True) -> Placement:
    """Resize around the center; axis: both, width, or height.

    With lock, keep proportions regardless of the axis.
    """
    sides = {"width": placement.width, "height": placement.height}
    if not lock and axis != "both":
        sides = {axis: sides[axis]}
    factor = _ZOOM_STEP ** notches
    # Stop at the limit rather than resizing in the opposite direction.
    if factor > 1:
        factor = max(1.0, min(factor, MAX_SIDE / max(sides.values())))
    else:
        factor = min(1.0, max(factor, MIN_SIDE / min(sides.values())))
    return replace(placement, **{name: side * factor for name, side in sides.items()})


def rotate(placement: Placement, degrees: float) -> Placement:
    """Rotate clockwise; store the angle in the range [-180, 180)."""
    return replace(placement, angle=(placement.angle + degrees + 180) % 360 - 180)


def grip_at(placement: Placement, x: float, y: float) -> Handle | str:
    """Return the drag target: resize handle, MOVE inside the frame, or TURN outside."""
    u, v = _along_sides(placement, x - placement.center_x, y - placement.center_y)
    inside = abs(u) < placement.width / 2 and abs(v) < placement.height / 2
    # Handles must not cover the entire center of a small image.
    reach = min(_GRAB_PX, min(placement.width, placement.height) / 4) if inside else _GRAB_PX
    distance, handle = min(
        (math.dist((x, y), handle_point(placement, handle)), handle) for handle in HANDLES
    )
    if distance <= reach:
        return handle
    return MOVE if inside else TURN


def stretch(
    start: Placement, handle: Handle, dx: float, dy: float, *,
    lock: bool = False, centered: bool = False,
) -> Placement:
    """Resize after dragging a handle by (dx, dy) from start.

    Keep the opposite side fixed, or the center with centered. lock keeps
    proportions for corner handles; side handles always change only their own axis.
    """
    u, v = handle
    grow_x, grow_y = _along_sides(start, dx, dy)
    times = 2 if centered else 1
    width, height = start.width + grow_x * u * times, start.height + grow_y * v * times
    if lock and u and v:
        # Project onto the diagonal to prevent jumps when the mouse moves sideways.
        square = start.width ** 2 + start.height ** 2
        factor = (width * start.width + height * start.height) / square
        smallest = min(1.0, MIN_SIDE / min(start.width, start.height))
        largest = max(1.0, MAX_SIDE / max(start.width, start.height))
        factor = min(largest, max(smallest, factor))
        width, height = start.width * factor, start.height * factor
    else:
        width, height = _limit(width, start.width), _limit(height, start.height)
    if centered:
        return replace(start, width=width, height=height)
    center_x, center_y = _to_screen(
        start, u * (width - start.width) / 2, v * (height - start.height) / 2
    )
    return replace(start, center_x=center_x, center_y=center_y, width=width, height=height)


def turn(
    start: Placement, grabbed: tuple[float, float], now: tuple[float, float], snap: bool = False
) -> Placement:
    """Rotate around the center following the mouse; snap uses 15-degree steps."""
    before, after = (
        math.degrees(math.atan2(y - start.center_y, x - start.center_x)) for x, y in (grabbed, now)
    )
    angle = start.angle + after - before
    if snap:
        angle = round(angle / _SNAP) * _SNAP
    return rotate(start, angle - start.angle)


def handle_point(placement: Placement, handle: Handle) -> tuple[float, float]:
    u, v = handle
    return _to_screen(placement, u * placement.width / 2, v * placement.height / 2)


def knob_point(placement: Placement) -> tuple[float, float]:
    """Rotation knob above the top edge."""
    return _to_screen(placement, 0, -placement.height / 2 - KNOB_PX)


def stretch_direction(placement: Placement, handle: Handle) -> int:
    """Handle direction on screen: 0 horizontal, 1 down-right, 2 vertical, 3 down-left."""
    degrees = math.degrees(math.atan2(handle[1], handle[0])) + placement.angle
    return round(degrees / 45) % 4


def change_opacity(opacity: float, delta: float) -> float:
    return round(min(MAX_OPACITY, max(MIN_OPACITY, opacity + delta)), 2)


def corners(placement: Placement) -> list[tuple[float, float]]:
    """Rotated image corners on screen, clockwise from the top-left corner."""
    cos = math.cos(math.radians(placement.angle))
    sin = math.sin(math.radians(placement.angle))
    half_w, half_h = placement.width / 2, placement.height / 2
    return [
        (placement.center_x + cos * u - sin * v, placement.center_y + sin * u + cos * v)
        for u, v in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h))
    ]


def bounds(placement: Placement, margin: int = 2) -> Rect:
    """Bounding rectangle containing the entire image, with the given margin."""
    xs, ys = zip(*corners(placement))
    return Rect(
        math.floor(min(xs)) - margin, math.floor(min(ys)) - margin,
        math.ceil(max(xs)) + margin, math.ceil(max(ys)) + margin,
    )


def _axes(placement: Placement) -> tuple[float, float]:
    angle = math.radians(placement.angle)
    return math.cos(angle), math.sin(angle)


def _along_sides(placement: Placement, dx: float, dy: float) -> tuple[float, float]:
    """Screen displacement -> displacement along the image width and height."""
    cos, sin = _axes(placement)
    return cos * dx + sin * dy, -sin * dx + cos * dy


def _to_screen(placement: Placement, u: float, v: float) -> tuple[float, float]:
    """Image point relative to the center along its sides -> screen point."""
    cos, sin = _axes(placement)
    return placement.center_x + cos * u - sin * v, placement.center_y + sin * u + cos * v


def _limit(side: float, before: float) -> float:
    """Stop at the limit; do not pull an already out-of-range side back in."""
    return min(max(MAX_SIDE, before), max(min(MIN_SIDE, before), side))
