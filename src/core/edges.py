"""Remove blurred edges and compression noise to avoid wasting strokes on them."""

from __future__ import annotations

import numpy as np

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # (dy, dx)
_MIN_CONTRAST = 60.0  # RGB; leave smoother transitions, such as photo shadows, unchanged
_MAX_OFFSET = 28.0  # RGB; maximum distance from an exact two-color blend
_NOISE = 45.0  # RGB; smaller differences count as noise rather than detail
_MIN_INK = 0.4  # ink fraction; below this, a thin-line pixel counts as background
_MAX_BLEND = 40.0  # RGB; beyond this distance from an ink/white blend is a distinct color


def clean_edges(pixels: np.ndarray, radius: int) -> np.ndarray:
    """Keep only clean colors along outlines; radius is the blur width in px.

    Remove noise before finding edges, or the noise becomes a "clean" edge color.
    """
    return smooth_noise(sharpen_edges(smooth_noise(pixels, radius), radius), radius)


def sharpen_edges(pixels: np.ndarray, radius: int) -> np.ndarray:
    """Replace a blend of two neighboring colors with the nearer of the two.

    A pixel is a blend if contrasting colors lie within radius on opposite sides
    and its color lies on the line between them. Preserve thin lines, which have
    the same color on both sides.
    """
    height, width = pixels.shape[:2]
    # Treat transparency as white background: neither will be painted.
    alpha = pixels[..., 3:].astype(np.float32) / 255
    colors = pixels[..., :3] * alpha + 255 * (1 - alpha)

    ys, xs = np.nonzero(_near_contrast(colors))
    center = colors[ys, xs]
    best = np.full(len(ys), _MIN_CONTRAST ** 2, dtype=np.float32)
    source_y, source_x = ys.copy(), xs.copy()

    for distance in range(1, radius + 1):
        for dy, dx in _DIRECTIONS:
            ay = np.clip(ys - dy * distance, 0, height - 1)
            ax = np.clip(xs - dx * distance, 0, width - 1)
            by = np.clip(ys + dy * distance, 0, height - 1)
            bx = np.clip(xs + dx * distance, 0, width - 1)
            first = colors[ay, ax]
            span = colors[by, bx] - first
            contrast = (span ** 2).sum(axis=1)
            offset = center - first
            share = (offset * span).sum(axis=1) / np.maximum(contrast, 1)
            error = ((offset - share[:, None] * span) ** 2).sum(axis=1)
            # The highest-contrast pair gives the clean colors at the transition edges.
            better = (contrast > best) & (error <= _MAX_OFFSET ** 2)
            better &= (share > 0) & (share < 1)
            best[better] = contrast[better]
            use_first = share < 0.5
            source_y[better] = np.where(use_first, ay, by)[better]
            source_x[better] = np.where(use_first, ax, bx)[better]

    result = pixels.copy()
    result[ys, xs] = pixels[source_y, source_x]
    return result


def smooth_noise(pixels: np.ndarray, radius: int) -> np.ndarray:
    """Average each pixel with similar neighbors along rows, then columns.

    Otherwise JPEG noise near outlines alternates between similar palette colors.
    Exclude dissimilar neighbors to avoid blurring edges.
    """
    colors = pixels[..., :3].astype(np.float32)
    opaque = pixels[..., 3] > 0
    for axis in (1, 0, 1, 0):
        colors = _smooth_axis(colors, opaque, radius, axis)
    result = pixels.copy()
    result[..., :3] = np.rint(colors)
    return result


def restore_lines(pixels: np.ndarray, paint: np.ndarray, reach: int) -> np.ndarray:
    """Restore clean colors in thin lines blended with white by antialiasing.

    Otherwise a one- or two-pixel black line turns gray. A line is thin if the
    background is within reach on both sides. Use the darkest nearby color.
    """
    height, width = paint.shape
    ys, xs = np.nonzero(paint)
    around = np.pad(paint, reach)
    thin = np.zeros(len(ys), dtype=bool)
    for dy, dx in _DIRECTIONS:
        before = around[ys + reach - dy * reach, xs + reach - dx * reach]
        after = around[ys + reach + dy * reach, xs + reach + dx * reach]
        thin |= ~(before | after)
    ys, xs = ys[thin], xs[thin]

    colors = pixels[..., :3].astype(np.float32)
    ink = np.where(paint, 765 - colors.sum(axis=2), 0)
    own = ink[ys, xs]
    best, source_y, source_x = own.copy(), ys.copy(), xs.copy()
    for dy in range(1 - reach, reach):
        for dx in range(1 - reach, reach):
            y, x = np.clip(ys + dy, 0, height - 1), np.clip(xs + dx, 0, width - 1)
            found = ink[y, x]
            better = found > best
            best[better] = found[better]
            source_y[better], source_x[better] = y[better], x[better]

    share = own / np.maximum(best, 1)
    blend = 255 - (255 - colors[source_y, source_x]) * share[:, None]
    mixed = np.abs(colors[ys, xs] - blend).max(axis=1) <= _MAX_BLEND
    pale = mixed & (share < _MIN_INK)
    result = pixels.copy()
    result[ys[mixed], xs[mixed], :3] = pixels[source_y[mixed], source_x[mixed], :3]
    result[ys[pale], xs[pale], 3] = 0
    return result


def _smooth_axis(
    colors: np.ndarray, opaque: np.ndarray, radius: int, axis: int
) -> np.ndarray:
    total, count = colors.copy(), np.ones(opaque.shape, dtype=np.float32)
    size = colors.shape[axis]
    for distance in range(1, min(radius, size - 1) + 1):
        near = [slice(None)] * 2
        far = [slice(None)] * 2
        near[axis], far[axis] = slice(0, size - distance), slice(distance, size)
        a, b = tuple(near), tuple(far)
        similar = ((colors[a] - colors[b]) ** 2).sum(axis=2) <= _NOISE ** 2
        similar &= opaque[a] & opaque[b]
        total[a] += colors[b] * similar[..., None]
        total[b] += colors[a] * similar[..., None]
        count[a] += similar
        count[b] += similar
    return total / count[..., None]


def _near_contrast(colors: np.ndarray) -> np.ndarray:
    """Pixels that differ from a neighbor: flat fills need no edge search."""
    changed = np.zeros(colors.shape[:2], dtype=bool)
    down = np.abs(np.diff(colors, axis=0)).max(axis=2) > 2
    right = np.abs(np.diff(colors, axis=1)).max(axis=2) > 2
    changed[1:] |= down
    changed[:-1] |= down
    changed[:, 1:] |= right
    changed[:, :-1] |= right
    return changed
