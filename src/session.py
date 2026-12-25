"""Connect calibration, overlay, and painting without depending on the UI.

Long-running tasks run one at a time in a background thread. F8 and F10 work globally:
the mouse is busy while painting, so the program buttons are out of reach.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from PIL import Image

from src.config import TRAINER_TITLE, Config, Point, save_config
from src.core import calibration
from src.core.background import remove_background
from src.core.brushes import GUESS, POSITIONS, Probe
from src.core.calibration import CalibrationError, Layout
from src.core.capture import Cancelled, wait_point
from src.core.hotkeys import VK_F8, VK_F10, HotkeyError, Hotkeys
from src.core.painter import Painter, Progress, State
from src.core.palette import Palette
from src.core.paths import Brush
from src.core.planner import (
    ColorMap, Placement, Plan, PlanSettings, Rect, Stroke, load_image, map_colors,
    plan_strokes, render_plan,
)
from src.core.preview import original_preview, to_png
from src.core.win32_input import Win32Screen, grab_screen
from src.overlay.placement import HELP, OutlineOverlay, PlacementOverlay
from src.overlay.transform import bounds, fit

# Use a placeholder location for the preview until the image is placed.
PREVIEW_CANVAS = Rect(500, 240, 1100, 840)

# Fewer strokes across the image would merge fine details.
_MIN_DETAIL = 40

_SETTLE_S = 0.4  # allow the game to redraw before capturing the screen
_DEBOUNCE_S = 0.25  # wait until the user finishes changing settings
_PLAN_SETTINGS = {
    "background_tolerance", "white_threshold", "dither", "brushes", "palette_colors",
    "overlap", "canvas",
}


class Listener(Protocol):
    """Methods are called from background threads."""

    def status(self, text: str, error: bool = False) -> None: ...
    def progress(self, progress: Progress) -> None: ...
    def changed(self) -> None: ...


class _Silent:
    def status(self, text: str, error: bool = False) -> None: ...
    def progress(self, progress: Progress) -> None: ...
    def changed(self) -> None: ...


class Session:
    def __init__(self, config: Config, path: Path, screen: Win32Screen) -> None:
        self.config = config
        self.listener: Listener = _Silent()
        self.countdown_s = 3.0

        self.image: Image.Image | None = None
        self.placement: Placement | None = None
        self.placed = False  # location confirmed with Enter; painting is allowed
        self.plan: Plan | None = None
        self.original_png: bytes | None = None
        self.plan_png: bytes | None = None
        self.done = 0  # Resume starts from this stroke
        self.job: str | None = None  # current background task

        self._path = path
        self._screen = screen
        self._lock = threading.RLock()
        self._cut_lock = threading.Lock()
        # Source, tolerance, and result: background removal takes time.
        self._cut: tuple[Image.Image, int, Image.Image] | None = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._measured = False  # brush measured since the last placement
        self._colors: tuple[tuple, ColorMap | None] | None = None  # inputs and result
        self._points: queue.Queue[Point | None] = queue.Queue()
        self._painter: Painter | None = None
        self._overlay: PlacementOverlay | None = None
        self._revision = 0
        self._plan_needed = threading.Event()
        self._hotkeys: Hotkeys | None = None

    def open(self) -> None:
        """Enable hotkeys and plan calculation."""
        threading.Thread(target=self._plan_loop, name="planner", daemon=True).start()
        hotkeys = Hotkeys({VK_F8: self.toggle_pause, VK_F10: self.cancel})
        try:
            self._hotkeys = hotkeys.__enter__()
        except HotkeyError as error:
            self.listener.status(f"{error}. Hotkeys are required for painting. Restart the program", True)

    def close(self) -> None:
        """Stop everything and wait for the thread to release the mouse button."""
        self.listener = _Silent()
        self.cancel()
        if self._thread:
            self._thread.join(3)
        if self._hotkeys:
            self._hotkeys.__exit__()

    # --- Image and settings ---

    def load(self, path: str) -> None:
        try:
            image = load_image(path)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.listener.status(f"Could not open the image: {error}", True)
            return
        self.image = image
        self.placed = False
        self.placement = fit(image.size, self.canvas, share=1 if self.config.canvas else 0.9)
        self.listener.status(
            f"Opened {image.width}×{image.height} image. Now click \"Place\""
        )
        self._request_plan()

    @property
    def canvas(self) -> Rect:
        return self.config.canvas or PREVIEW_CANVAS

    @property
    def background_left(self) -> bool:
        """Background removal found nothing: already transparent or not a solid color."""
        cut = self._cut
        return bool(cut) and cut[1] > 0 and cut[0] is cut[2]

    def _picture(self) -> Image.Image:
        """Return the image with its background removed."""
        with self._cut_lock:
            image, tolerance = self.image, self.config.background_tolerance
            if self._cut is None or self._cut[0] is not image or self._cut[1] != tolerance:
                self._cut = image, tolerance, remove_background(image, tolerance)
            return self._cut[2]

    @property
    def brush_is_coarse(self) -> bool:
        """The brush is too large to reproduce fine image details."""
        if self.placement is None:
            return False
        side = min(self.placement.width, self.placement.height)
        return side / self._plan_settings().brushes[0].px < _MIN_DETAIL

    def update(self, **changes: object) -> None:
        """Update and save settings; recalculate the plan if needed."""
        changes = {k: v for k, v in changes.items() if getattr(self.config, k) != v}
        if not changes:
            return
        for name, value in changes.items():
            setattr(self.config, name, value)
        if "dry_run" in changes:
            self.done = 0  # dry-run strokes were not painted on the canvas
        self._save()
        if _PLAN_SETTINGS & changes.keys():
            self._request_plan()
        self.listener.changed()

    def _save(self) -> None:
        try:
            save_config(self.config, self._path)
        except OSError as error:
            self.listener.status(f"Settings were not saved: {error}", True)

    def restart(self) -> None:
        """Start from the first stroke on the next run."""
        self.done = 0
        self.listener.changed()

    # --- Commands ---

    def calibrate_palette(self) -> bool:
        return self._launch("calibration \"Color\"", self._calibrate_palette)

    def calibrate_slider(self) -> bool:
        return self._launch("calibration \"Size\"", self._calibrate_slider)

    def open_overlay(self) -> bool:
        if self.image is None:
            self.listener.status("Choose an image first", True)
            return False
        return self._launch("placement", self._place)

    def start_painting(self) -> bool:
        return self._launch("painting", self._paint)

    def toggle_pause(self) -> None:
        if painter := self._painter:
            painter.toggle_pause()

    def cancel(self) -> None:
        self._cancel.set()
        self._points.put(None)
        if painter := self._painter:
            painter.stop()
        if overlay := self._overlay:
            overlay.close()

    # --- Background thread ---

    def _launch(self, name: str, work: Callable[[], None]) -> bool:
        with self._lock:
            if self.job:
                self.listener.status(f"Finish the current task first: {self.job}. Cancel: F10", True)
                return False
            self.job = name
            self._cancel.clear()
            self._points = queue.Queue()
            self._thread = threading.Thread(
                target=self._run_job, args=(work,), name="job", daemon=True
            )
            self._thread.start()
        self.listener.changed()
        return True

    def _run_job(self, work: Callable[[], None]) -> None:
        try:
            work()
        except Cancelled:
            self.listener.status("Canceled")
        except (OSError, ValueError) as error:
            self.listener.status(f"Error: {error}", True)
        except Exception as error:
            traceback.print_exc()
            self.listener.status(f"Program error: {error}. See the terminal for details", True)
        finally:
            self.job = None
            self.listener.changed()

    def _sleep(self, seconds: float) -> None:
        if self._cancel.wait(seconds):
            raise Cancelled

    # --- Calibration ---

    def _ask(self, text: str) -> Point:
        self.listener.status(text)
        return wait_point(
            self._screen, self.config.window_title, self._points, True,
            lambda other: self.listener.status(f"{text}. Ignored: this is the \"{other}\" window"),
        )

    def _calibrate_palette(self) -> None:
        first = self._ask("\"Color\" 1/2: click the center of the TOP-LEFT color")
        last = self._ask("\"Color\" 2/2: click the center of the BOTTOM-RIGHT color")
        cells = calibration.palette_cells(first, last)
        area = calibration.palette_area(cells)
        self.listener.status("Sampling colors: move the cursor and this window away from the \"Color\" panel")
        while area.contains(*self._screen.position()):
            self._sleep(0.05)
        self._sleep(_SETTLE_S)
        if self._screen.foreground()[1] != self.config.window_title:
            raise CalibrationError("The game window lost focus; colors were not sampled. Try again")
        colors = calibration.sample_colors(grab_screen(area), area, cells)
        if problem := calibration.palette_problem(colors):
            raise CalibrationError(problem)
        self.update(palette_first=first, palette_last=last, palette_colors=colors)
        self.listener.status("\"Color\" is ready; 32 colors sampled")

    def _calibrate_slider(self) -> None:
        start = self._ask("\"Size\" 1/2: click the very START of the slider")
        end = self._ask("\"Size\" 2/2: click the very END of the slider")
        calibration.slider_point(start, end, 0)  # verify that the points are distinct
        self._measured = False
        self.update(slider_start=start, slider_end=end, brushes=[])
        self.listener.status("\"Size\" is ready")

    # --- Overlay ---

    def _place(self) -> None:
        window = self._game_window()
        overlay = PlacementOverlay(
            self._picture(), self.placement, Palette(self.config.palette_colors),
            self._plan_settings(),
            opacity=self.config.overlay_opacity, lock_aspect=self.config.lock_aspect,
        )
        self._overlay = overlay
        self.listener.status(HELP)
        try:
            if self._cancel.is_set():
                raise Cancelled
            placement = overlay.run()
        finally:
            self._overlay = None
        window = window or self._game_window()
        focused = bool(window) and self._screen.focus(window)
        self.update(overlay_opacity=overlay.opacity)
        if placement is None:
            self.listener.status("Placement canceled")
            return
        if not focused:
            raise ValueError(
                f"The \"{self.config.window_title}\" window was not found or is minimized; location not saved"
            )
        picture = bounds(placement)
        canvas = self._paint_area(picture, window)
        self.placement, self.placed = placement, True
        self._measured = False  # the camera may have moved, changing the on-screen brush size
        self.update(canvas=canvas)
        self._request_plan()
        text = "Location saved; calculating strokes. Do not move the camera now"
        if canvas != picture:
            text = "Location saved, but the image edge was clipped: it overlaps controls or lies outside the game window"
        self.listener.status(text)

    def _paint_area(self, wanted: Rect, window: int) -> Rect:
        return calibration.paint_area(
            self.config, wanted, self._screen.client_area(window),
            # The trainer has no top controls; the canvas starts at the top.
            top_buttons=self.config.window_title != TRAINER_TITLE,
        )

    def _game_window(self) -> int:
        window, title = self._screen.foreground()
        if title == self.config.window_title:
            return window
        return self._screen.find_window(self.config.window_title)

    # --- Painting ---

    def _paint(self) -> None:
        if missing := self.config.missing():
            raise CalibrationError("Not calibrated: " + ", ".join(missing))
        if self.image is None:
            raise ValueError("Choose an image first")
        if not self.placed:
            raise ValueError("Place the image first: click \"Place\", then press Enter")
        plan, start = self.plan, self.done
        if plan is None:
            raise ValueError("The plan is still being calculated. Wait a few seconds")
        if not plan.strokes:
            raise ValueError("Nothing to paint: the image is transparent or white")
        window = self._game_window()
        if not window:
            raise ValueError(f"The \"{self.config.window_title}\" window was not found")
        self._screen.focus(window)
        countdown_s = self.countdown_s
        if not self.config.dry_run and not self._measured:
            self._set_brushes(self._measure_brushes())
            self._measured = True
            plan, start, countdown_s = self.plan, 0, 0
        layout = Layout.from_config(self.config, positions=[b.position for b in plan.brushes])
        outline = OutlineOverlay(self.placement) if self.config.show_outline else nullcontext()
        with outline:
            result = self._run_painter(
                layout, plan, self.config.dry_run, start, countdown_s=countdown_s,
                on_progress=lambda progress: self.listener.progress(progress),
            )
        if self.plan is plan:
            self.done = 0 if result.state == State.DONE else result.done

    def _measure_brushes(self) -> list[Brush]:
        """Make test strokes within the image, smallest brush first; painting covers them."""
        canvas = self.config.canvas
        layout = Layout.from_config(self.config, positions=POSITIONS)
        probe = Probe(self._colors[1], canvas, self.config.palette_colors)
        self.listener.status(
            f"Starting in {self.countdown_s:g} s. Measuring the brush first; do not touch the mouse"
        )
        self._draw_probe(layout, (), self.countdown_s)
        before = grab_screen(canvas)
        for number, position in enumerate(POSITIONS):
            stroke = probe.next_stroke(before)
            if stroke is None:
                break
            self.listener.status(f"Measuring the brush: test stroke {number + 1}")
            self._draw_probe(layout, (replace(stroke, brush=number),), 0)
            after = grab_screen(canvas)
            probe.add(position, before, after)
            before = after
        return probe.brushes()

    def _draw_probe(
        self, layout: Layout, strokes: tuple[Stroke, ...], countdown_s: float
    ) -> None:
        """Paint and move the cursor off the canvas to keep it out of the capture."""
        result = self._run_painter(
            layout, Plan(strokes, layout.canvas, ()), False, countdown_s=countdown_s, park=True
        )
        if result.state != State.DONE:
            raise CalibrationError(result.message)
        self._sleep(_SETTLE_S)

    def _set_brushes(self, brushes: list[Brush]) -> None:
        """Immediately recalculate the plan using the measured brushes."""
        self.listener.status(f"Brush sizes: {len(brushes)}. Calculating strokes")
        with self._lock:
            self.config.brushes = brushes
            self._revision += 1
            self.plan, self.done = None, 0
        self._save()
        self.rebuild_plan()
        if self.plan is None or not self.plan.strokes:
            raise ValueError("Could not calculate strokes. Place the image again")

    def _selected_color(self) -> int | None:
        cells = calibration.palette_cells(self.config.palette_first, self.config.palette_last)
        area = calibration.palette_area(cells)
        return calibration.selected_cell(grab_screen(area), area, cells)

    def _run_painter(
        self, layout: Layout, plan: Plan, dry_run: bool, start: int = 0, *,
        countdown_s: float, park: bool = False,
        on_progress: Callable[[Progress], None] = lambda progress: None,
    ) -> Progress:
        painter = Painter(
            self._screen, layout, plan, self.config.timings, self.config.window_title,
            dry_run=dry_run, countdown_s=countdown_s, park=park,
            selected_color=self._selected_color, on_progress=on_progress,
        )
        self._painter = painter
        try:
            if self._cancel.is_set():
                raise Cancelled
            return painter.run(start)
        finally:
            self._painter = None

    # --- Plan ---

    def _plan_settings(self) -> PlanSettings:
        return PlanSettings(
            brushes=tuple(self.config.brushes) or GUESS,
            overlap=self.config.overlap,
            white_threshold=self.config.white_threshold,
            dither=self.config.dither,
        )

    def _request_plan(self) -> None:
        with self._lock:
            self._revision += 1
            self.plan = None
            self.done = 0
        self._plan_needed.set()
        self.listener.changed()

    def _plan_loop(self) -> None:
        while True:
            self._plan_needed.wait()
            time.sleep(_DEBOUNCE_S)
            self._plan_needed.clear()
            try:
                self.rebuild_plan()
            except (ValueError, MemoryError) as error:
                self.listener.status(f"Could not calculate the plan: {error}", True)
            except Exception as error:
                traceback.print_exc()
                self.listener.status(f"Plan calculation error: {error}", True)

    def rebuild_plan(self) -> None:
        """Calculate the plan and discard outdated results."""
        with self._lock:
            revision, image, placement = self._revision, self.image, self.placement
            canvas, settings = self.canvas, self._plan_settings()
            colors = tuple(self.config.palette_colors)
        if image is None or placement is None:
            return
        palette = Palette(colors)
        picture = self._picture()
        # Color mapping is slow and does not depend on the brush.
        key = (picture, placement, canvas, colors, settings.white_threshold, settings.dither)
        if self._colors is None or self._colors[0] != key:
            self._colors = key, map_colors(picture, placement, canvas, palette, settings)
        plan = plan_strokes(self._colors[1], canvas, palette, settings)
        original = to_png(original_preview(image, placement, canvas))
        drawn = to_png(render_plan(plan, palette))
        with self._lock:
            if revision != self._revision:
                return
            self.plan, self.original_png, self.plan_png = plan, original, drawn
        self.listener.changed()
