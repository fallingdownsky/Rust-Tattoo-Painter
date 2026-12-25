"""Console calibration and drawing, without the GUI.

python -m tools.paint calibrate          locate Color, the canvas, and Size
python -m tools.paint draw image.png     move along strokes WITHOUT clicking
python -m tools.paint draw image.png --click   draw with clicks

Only the GUI (src.main) measures the brush; this tool uses its latest measurements.

Add --trainer immediately after tools.paint to use the trainer instead of the game.
"""

from __future__ import annotations

import argparse
import queue
import threading
import time
from dataclasses import replace
from pathlib import Path

from src.config import (
    DEFAULT_PATH, TRAINER_PATH, TRAINER_TITLE, Config, ConfigError, Point, load_config, save_config,
)
from src.core import calibration
from src.core.background import remove_background
from src.core.brushes import GUESS
from src.core.calibration import CalibrationError, Layout
from src.core.capture import Cancelled, wait_point
from src.core.hotkeys import VK_F6, VK_F8, VK_F9, VK_F10, HotkeyError, Hotkeys
from src.core.painter import Painter, Progress, State
from src.core.palette import Palette
from src.core.planner import Placement, Plan, PlanSettings, build_plan, load_image
from src.core.win32_input import Win32Screen, enable_dpi_awareness, grab_screen

SETTLE_S = 0.4  # allow the game to redraw before capturing the screen


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration and drawing")
    parser.add_argument("--trainer", action="store_true", help="use the trainer window")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("calibrate", help="locate Color, the canvas, and Size")
    draw = commands.add_parser("draw", help="move the mouse along the image strokes")
    draw.add_argument("image")
    draw.add_argument("--click", action="store_true", help="hold the left mouse button; otherwise, do a dry run")
    draw.add_argument("--strokes", type=int, help="only the first N strokes")
    draw.add_argument("--scale", type=float, default=0.9, help="canvas fraction, 0–1")
    draw.add_argument("--angle", type=float, default=0, help="clockwise rotation, degrees")
    args = parser.parse_args()

    path = TRAINER_PATH if args.trainer else DEFAULT_PATH
    try:
        enable_dpi_awareness()
        config = load_config(path)
        if args.trainer:
            config.window_title = TRAINER_TITLE
        screen = Win32Screen()
        if args.command == "calibrate":
            calibrate(screen, config, path)
        else:
            draw_image(screen, config, args)
    except Cancelled:
        print("Cancelled; nothing saved")
    except (ConfigError, CalibrationError, HotkeyError, OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error


# --- Calibration ---

def calibrate(screen: Win32Screen, config: Config, path: Path) -> None:
    print(f"Open the \"{config.window_title}\" window. F10: cancel.\n")
    points: queue.Queue[Point | None] = queue.Queue()
    keys = {
        VK_F6: lambda: points.put(screen.position()),
        VK_F10: lambda: points.put(None),
    }
    with Hotkeys(keys):
        def ask(text: str, click: bool = True) -> Point:
            how = "click, or hover and press F6" if click else "hover and press F6; do NOT click"
            print(f"{text}: {how}")
            point = wait_point(
                screen, config.window_title, points, click,
                lambda other: print(f"  ignored: this is the \"{other}\" window"),
            )
            print(f"  accepted: {point}")
            return point

        config.palette_first = ask("1/6. Color: center of the TOP-LEFT color")
        config.palette_last = ask("2/6. Color: center of the BOTTOM-RIGHT color")
        cells = calibration.palette_cells(config.palette_first, config.palette_last)
        config.canvas = calibration.canvas_from_corners(
            ask("3/6. Canvas: top-left corner", click=False),
            ask("4/6. Canvas: bottom-right corner", click=False),
        )
        config.slider_start = ask("5/6. Size: START of the slider")
        config.slider_end = ask("6/6. Size: END of the slider")

        area = calibration.palette_area(cells)
        print("Capturing colors. Move the cursor away from Color")
        while _inside(area, screen.position()):
            _raise_if_cancelled(points)
            time.sleep(0.05)
        time.sleep(SETTLE_S)
        if screen.foreground()[1] != config.window_title:
            raise CalibrationError("Another window is covering the game; colors were not captured. Calibrate again")
        colors = calibration.sample_colors(grab_screen(area), area, cells)

    problem = calibration.palette_problem(colors)
    if problem:
        raise CalibrationError(problem)
    config.palette_colors = colors
    config.brushes = []  # the slider may have moved, invalidating the old measurements
    Layout.from_config(config)
    save_config(config, path)
    print(f"\nDone; saved to {path}. Canvas: {config.canvas.width}×{config.canvas.height} px")
    print("Next: run the draw command with an image")


# --- Drawing ---

def draw_image(screen: Win32Screen, config: Config, args: argparse.Namespace) -> None:
    if args.click and not config.brushes:
        raise CalibrationError("The brush has not been measured yet: draw once using src.main")
    brushes = tuple(config.brushes) or GUESS
    layout = Layout.from_config(config, positions=[brush.position for brush in brushes])
    if args.scale <= 0:
        raise ValueError("--scale must be greater than 0")
    canvas = config.canvas
    image = remove_background(load_image(args.image), config.background_tolerance)
    scale = args.scale * min(canvas.width / image.width, canvas.height / image.height)
    placement = Placement(
        (canvas.left + canvas.right) / 2, (canvas.top + canvas.bottom) / 2,
        image.width * scale, image.height * scale, args.angle,
    )
    settings = PlanSettings(
        brushes=brushes, overlap=config.overlap, white_threshold=config.white_threshold
    )
    plan = build_plan(image, placement, canvas, Palette(config.palette_colors), settings)
    if args.strokes:
        plan = replace(plan, strokes=plan.strokes[:args.strokes])
    if not plan.strokes:
        raise ValueError("Nothing to draw: the image is transparent or white")

    print(f"Strokes: {len(plan.strokes)}, colors: {plan.color_count}, "
          f"about {plan.estimate_seconds(config.timings) / 60:.1f} min")
    if plan.exceeds(config.stroke_limit):
        print(f"WARNING: more than {config.stroke_limit} strokes; the server may not save the tattoo")
    print("Set these manually in the editor: Spacing 0.01, Opacity 1.00")
    print("MODE: drawing" if args.click else "MODE: dry run, no clicks")
    print(f"Open the \"{config.window_title}\" window. F9: Start; F8: Pause; F10: Stop.")
    paint(screen, config, layout, plan, dry_run=not args.click)


def paint(
    screen: Win32Screen, config: Config, layout: Layout, plan: Plan, *, dry_run: bool
) -> Progress:
    """Draw in a background thread. Wait for F9; allow resuming after a stop."""
    start_pressed, exit_pressed = threading.Event(), threading.Event()
    current: Painter | None = None

    def on_pause() -> None:
        if current:
            current.toggle_pause()

    def on_stop() -> None:
        if current:
            current.stop()
        else:
            exit_pressed.set()

    result = Progress(State.STOPPED, 0, len(plan.strokes))
    keys = {VK_F9: start_pressed.set, VK_F8: on_pause, VK_F10: on_stop}
    with Hotkeys(keys):
        while True:
            while not start_pressed.wait(0.1):
                if exit_pressed.is_set():
                    return result
            painter = current = Painter(
                screen, layout, plan, config.timings, config.window_title,
                dry_run=dry_run, on_progress=show_progress,
            )
            results: list[Progress] = []
            thread = threading.Thread(
                target=lambda: results.append(painter.run(result.done)), name="painter"
            )
            thread.start()
            try:
                while thread.is_alive():
                    thread.join(0.1)
            finally:
                painter.stop()
                thread.join()
            current = None
            start_pressed.clear()
            if not results:
                raise OSError("The drawing thread failed; see the error above")
            result = results[0]
            if result.state == State.DONE:
                return result
            print("F9: Resume from here; F10: exit")


def show_progress(progress: Progress) -> None:
    line = f"{progress.state.value}: {progress.done}/{progress.total}"
    if progress.state == State.PAINTING:
        print(f"\r{line}   ", end="", flush=True)
    else:
        print(f"\n{line}. {progress.message}".rstrip(". "))


def _inside(area, point: Point) -> bool:
    return area.left <= point[0] < area.right and area.top <= point[1] < area.bottom


def _raise_if_cancelled(points: queue.Queue[Point | None]) -> None:
    while not points.empty():
        if points.get_nowait() is None:
            raise Cancelled


if __name__ == "__main__":
    main()
