"""Remove a plain background, including gradients, shadows, folds, and compression noise.

Estimate the background color from the image edges. Remove similar areas reachable
from the edges and matching gaps inside the artwork. Also remove faint remnants
disconnected from the artwork so they do not produce unnecessary lines.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from src.core.edges import smooth_noise
from src.core.paths import brush_rows, dilate, erode

_WORK_SIDE = 2000  # images are never larger on screen; extra pixels only slow processing
_BORDER = 0.04  # width of the strip used to estimate the background color
_FRAME = 0.01  # isolated lines at the very edge: screenshot or scan borders
_MIN_SHARE = 0.5  # minimum background share of the border strip
_SAMPLES = 50_000  # enough edge samples for an accurate estimate
_FITS = 8
_STRONG = 1.5  # real details differ by this multiple of the tolerance
_SAME = 1 / 3  # an internal gap is background only if its color is almost identical
_SPECK = 1e-5  # fraction of image area; anything smaller is a speck
_MAX_BLEND = 25.0  # RGB; beyond this distance from an ink/background blend is a distinct color


def remove_background(image: Image.Image, tolerance: float) -> Image.Image:
    """Make the background transparent; tolerance allows 0–255 variation per channel.

    Return the original image if the background is already transparent or indistinguishable.
    """
    if tolerance <= 0:
        return image
    picture = image.convert("RGBA")
    picture.thumbnail((_WORK_SIDE, _WORK_SIDE))
    pixels = np.array(picture)
    opaque = pixels[..., 3] >= 128
    smooth = smooth_noise(pixels, 2)[..., :3].astype(np.float32)
    backdrop = _fit_backdrop(smooth, opaque, tolerance)
    if backdrop is None:
        return image

    distance = np.abs(smooth - backdrop).max(axis=2)
    distance[~opaque] = 0
    fringe = min(6, max(2, round(max(opaque.shape) / 400)))  # blurred edge width, px
    empty = _find_background(distance, tolerance, fringe)
    empty = _trim_fringe(empty, distance, fringe)
    if (empty | ~opaque).all():
        return image
    _restore_edge_colors(pixels, backdrop, empty)
    pixels[empty, 3] = 0
    return Image.fromarray(pixels)


def label(mask: np.ndarray, diagonal: bool = False) -> tuple[np.ndarray, int]:
    """Return connected-component labels (0 outside mask) and the component count.

    Split rows into solid runs and merge runs that touch the neighboring row.
    """
    height, width = mask.shape
    result = np.zeros(mask.shape, dtype=np.int32)
    cuts = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(cuts == 1)
    ends = np.nonzero(cuts == -1)[1]
    count = len(rows)
    if count == 0:
        return result, 0

    # Global point indices let binary search find neighbors in the next row.
    stride, reach = width + 2, int(diagonal)
    first, last = rows * stride + starts + 1, rows * stride + ends + 1
    low = np.searchsorted(last, first + stride - reach, side="right")
    high = np.searchsorted(first, last + stride + reach, side="left")
    pairs = np.maximum(high - low, 0)
    upper = np.repeat(np.arange(count), pairs)
    lower = np.arange(len(upper)) + np.repeat(low - (np.cumsum(pairs) - pairs), pairs)

    root = np.arange(count)
    while True:
        a, b = root[upper], root[lower]
        if np.array_equal(a, b):
            break
        smaller = np.minimum(a, b)
        np.minimum.at(root, a, smaller)
        np.minimum.at(root, b, smaller)
        while not np.array_equal(root[root], root):
            root = root[root]
    names, numbers = np.unique(root, return_inverse=True)
    result[mask] = np.repeat(numbers + 1, ends - starts)
    return result, len(names)


def _fit_backdrop(
    colors: np.ndarray, opaque: np.ndarray, tolerance: float
) -> np.ndarray | None:
    """Smoothly varying background color per pixel; None if no plain background is found."""
    height, width = opaque.shape
    border = _border_zone(opaque.shape, _BORDER)
    if opaque[border].mean() < _MIN_SHARE:
        return None  # background is already removed
    ys, xs = np.nonzero(border & opaque)
    step = 1 + len(ys) // _SAMPLES
    ys, xs = ys[::step], xs[::step]
    known = colors[ys, xs]
    x, y = np.linspace(-1, 1, width), np.linspace(-1, 1, height)
    px, py = x[xs], y[ys]
    terms = np.stack([np.ones_like(px), px, py, px * px, py * py, px * py], axis=1)

    # Start with the most common color and gradually include its smooth variations.
    bins = (known // 16).astype(np.int64) @ np.array([256, 16, 1])
    start = np.median(known[bins == np.bincount(bins).argmax()], axis=0)
    near = np.abs(known - start).max(axis=1) <= tolerance
    for _ in range(_FITS):
        if not near.any():
            return None
        factors = np.linalg.lstsq(terms[near], known[near], rcond=None)[0]
        near = np.abs(known - terms @ factors).max(axis=1) <= tolerance
    if near.mean() < _MIN_SHARE:
        return None

    x, y = x[None, :, None].astype(np.float32), y[:, None, None].astype(np.float32)
    base, by_x, by_y, by_xx, by_yy, by_xy = factors.astype(np.float32)
    result = base + by_x * x + by_y * y + by_xx * x * x + by_yy * y * y + by_xy * x * y
    return np.clip(result, 0, 255)


def _find_background(distance: np.ndarray, tolerance: float, fringe: int) -> np.ndarray:
    """Background mask based on each pixel's difference from the background color."""
    border = _border_zone(distance.shape, _BORDER)
    labels, count = label(distance <= tolerance)
    size = np.bincount(labels.ravel(), minlength=count + 1)
    total = np.bincount(labels.ravel(), weights=distance.ravel(), minlength=count + 1)
    same = total <= _SAME * tolerance * size
    empty = _choose(labels, _has(labels, border, count) | same)

    # Pale strips along the background boundary: blur, compression noise, or folds.
    strong = distance > _STRONG * tolerance
    pale = ~empty & ~strong
    labels, count = label(pale, diagonal=True)
    wide = _has(labels, erode(pale, brush_rows(2 * fringe + 3)), count)
    touching = _has(labels, pale & dilate(empty, brush_rows(3)), count)
    empty |= _choose(labels, touching & ~wide)

    # Isolated remnants: pale, tiny, or a line along the image edge.
    labels, count = label(~empty, diagonal=True)
    size = np.bincount(labels.ravel(), minlength=count + 1)
    inside = _has(labels, ~_border_zone(distance.shape, _FRAME), count)
    lost = ~_has(labels, strong, count) | ~inside | (size < _SPECK * distance.size)
    return empty | _choose(labels, lost)


def _trim_fringe(empty: np.ndarray, distance: np.ndarray, steps: int) -> np.ndarray:
    """Remove boundary pixels that contain more background than ink."""
    around = Image.fromarray(distance.astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
    faint = distance < 0.5 * np.asarray(around)
    for _ in range(steps):
        edge = ~empty & faint & dilate(empty, brush_rows(3))
        if not edge.any():
            break
        empty = empty | edge
    return empty


def _restore_edge_colors(pixels: np.ndarray, backdrop: np.ndarray, empty: np.ndarray) -> None:
    """Restore clean edge colors to avoid leaving a background-colored fringe."""
    height, width = empty.shape
    ys, xs = np.nonzero(~empty & dilate(empty, brush_rows(5)))
    colors = pixels[..., :3].astype(np.float32)
    distance = np.abs(colors - backdrop).max(axis=2)
    distance[empty] = 0
    own = distance[ys, xs]
    best, source_y, source_x = own.copy(), ys.copy(), xs.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            y, x = np.clip(ys + dy, 0, height - 1), np.clip(xs + dx, 0, width - 1)
            found = distance[y, x]
            better = found > best
            best[better] = found[better]
            source_y[better], source_x[better] = y[better], x[better]

    base = backdrop[ys, xs]
    share = (own / np.maximum(best, 1))[:, None]
    blend = base + (colors[source_y, source_x] - base) * share
    mixed = np.abs(colors[ys, xs] - blend).max(axis=1) <= _MAX_BLEND
    pixels[ys[mixed], xs[mixed], :3] = pixels[source_y[mixed], source_x[mixed], :3]


def _border_zone(shape: tuple[int, int], share: float) -> np.ndarray:
    """Border strip with width share times the shorter image side."""
    depth = max(2, round(share * min(shape)))
    zone = np.ones(shape, dtype=bool)
    zone[depth:-depth, depth:-depth] = False
    return zone


def _has(labels: np.ndarray, mask: np.ndarray, count: int) -> np.ndarray:
    """For each component, report whether it contains any pixels from mask."""
    return np.bincount(labels[mask], minlength=count + 1) > 0


def _choose(labels: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Pixels in the selected components; label 0 is not a component."""
    chosen = chosen.copy()
    chosen[0] = False
    return chosen[labels]
