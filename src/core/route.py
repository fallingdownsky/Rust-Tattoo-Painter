"""Order strokes so each starts near the previous endpoint, like an engraver."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.core.paths import Point

_SWEEPS = 4
_MAX_LINES = 3000  # optimizing larger routes takes too long
_MIN_GAIN_PX = 0.5


def shortest_route(lines: Sequence[Sequence[Point]], start: Point) -> list[tuple[int, bool]]:
    """Ordered line indices and drawing directions, beginning near start."""
    if not lines:
        return []
    ends = np.array([(line[0], line[-1]) for line in lines], dtype=np.float64)
    order, flipped = _nearest_first(ends, np.array(start, dtype=np.float64))
    if len(lines) <= _MAX_LINES:
        _untangle(ends, order, flipped, np.array(start, dtype=np.float64))
    return list(zip(order.tolist(), flipped.tolist()))


def _nearest_first(ends: np.ndarray, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repeatedly pick the nearest unused line, considering both endpoints."""
    count = len(ends)
    order, flipped = np.zeros(count, dtype=np.int64), np.zeros(count, dtype=bool)
    free = np.ones(count, dtype=bool)
    for i in range(count):
        distance = ((ends - place) ** 2).sum(axis=2)
        distance[~free] = np.inf
        number, side = divmod(int(distance.argmin()), 2)
        order[i], flipped[i], free[number] = number, side == 1, False
        place = ends[number, 1 - side]
    return order, flipped


def _untangle(
    ends: np.ndarray, order: np.ndarray, flipped: np.ndarray, start: np.ndarray
) -> None:
    """Reverse route sections while doing so shortens the route (2-opt).

    Otherwise skipped strokes remain at the end, making the mouse jump across the image.
    """
    side = flipped.astype(np.int64)
    enter, leave = ends[order, side], ends[order, 1 - side]
    for _ in range(_SWEEPS):
        improved = False
        for i in range(len(order)):
            before = leave[i - 1] if i else start
            now = _length(enter[i] - before) + _to_next(leave[i:], enter[i + 1:])
            turned = _length(leave[i:] - before) + _to_next(enter[i], enter[i + 1:])
            gain = now - turned
            best = int(gain.argmax())
            if gain[best] < _MIN_GAIN_PX:
                continue
            part = slice(i, i + best + 1)
            order[part] = order[part][::-1].copy()
            flipped[part] = ~flipped[part][::-1]
            enter[part], leave[part] = leave[part][::-1].copy(), enter[part][::-1].copy()
            improved = True
        if not improved:
            break


def _to_next(points: np.ndarray, following: np.ndarray) -> np.ndarray:
    """Distances to the next line start; no travel is needed after the last line."""
    if points.ndim == 2:
        points = points[:-1]
    return np.append(_length(following - points), 0.0)


def _length(delta: np.ndarray) -> np.ndarray:
    return np.hypot(delta[..., 0], delta[..., 1])
