"""Offline simulation: save an "original | result" PNG and print statistics.

Example: python -m tools.simulate cat.png --brush 3 6 12 --width 400 --angle 15
"""

from __future__ import annotations

import argparse

from PIL import Image

from src.core.background import remove_background
from src.core.palette import Palette
from src.core.paths import Brush
from src.core.planner import (
    DEFAULT_STROKE_LIMIT, SKIN, TIMING_PRESETS, Placement, PlanSettings, Rect,
    build_plan, load_image, place_image, render_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a tattoo in a PNG image")
    parser.add_argument("image", help="PNG, JPG, or WebP")
    parser.add_argument("--out", default="simulation.png")
    parser.add_argument("--canvas", type=int, nargs=2, default=(600, 600), metavar=("W", "H"))
    parser.add_argument("--width", type=float, help="image width, px (default: fit to canvas)")
    parser.add_argument("--height", type=float, help="image height, px (default: keep proportions)")
    parser.add_argument("--angle", type=float, default=0, help="clockwise rotation, degrees")
    parser.add_argument(
        "--brush", type=float, nargs="+", default=(3, 6, 12, 24), help="brush diameters, px"
    )
    parser.add_argument("--background", type=int, default=25, help="background removal; 0 disables it")
    parser.add_argument("--white", type=int, default=240, help="white threshold")
    parser.add_argument("--limit", type=int, default=DEFAULT_STROKE_LIMIT)
    parser.add_argument("--dither", action="store_true", help="Floyd-Steinberg")
    args = parser.parse_args()

    image = load_image(args.image)
    canvas = Rect(0, 0, *args.canvas)
    if args.width:
        width = args.width
    elif args.height:
        width = args.height * image.width / image.height
    else:
        width = image.width * min(canvas.width / image.width, canvas.height / image.height)
    height = args.height or width * image.height / image.width
    placement = Placement(canvas.width / 2, canvas.height / 2, width, height, args.angle)
    settings = PlanSettings(
        brushes=tuple(Brush.hard(px) for px in sorted(args.brush)),
        white_threshold=args.white, dither=args.dither,
    )

    palette = Palette()
    picture = remove_background(image, args.background)
    plan = build_plan(picture, placement, canvas, palette, settings)

    sheet = Image.new("RGB", (canvas.width * 2 + 10, canvas.height), (13, 17, 23))
    sheet.paste(SKIN, (0, 0, canvas.width, canvas.height))
    placed = place_image(image, placement, canvas)
    if placed:
        pixels, left, top = placed
        original = Image.fromarray(pixels)
        sheet.paste(original, (left, top), original)
    sheet.paste(render_plan(plan, palette), (canvas.width + 10, 0))
    sheet.save(args.out)

    print(f"Strokes: {len(plan.strokes)}, colors: {plan.color_count}, "
          f"brush sizes: {plan.size_count}")
    for name, timings in TIMING_PRESETS.items():
        print(f"{name}: {plan.estimate_seconds(timings) / 60:.1f} min")
    if plan.exceeds(args.limit):
        print(f"WARNING: more than {args.limit} strokes; the server may not save the tattoo")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
