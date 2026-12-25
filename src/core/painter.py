"""Paint a plan with the mouse and stop on any user interference.

Click only within Layout zones. Can be checked with a fake screen without Windows.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from typing import Protocol

from src.config import Point
from src.core.calibration import Layout
from src.core.planner import TRAVEL_PX_S, Plan, Stroke, Timings

_STEP_S = 0.008  # delay between mouse movement steps
_CHECK_S = 0.01  # stop-check interval while waiting
_TOLERANCE_PX = 3  # larger movement means the user moved the mouse
_CORNER_PX = 2
_REFOCUS_S = 0.3
_PICK_ATTEMPTS = 3


class Screen(Protocol):
    """Required system interface; Win32Screen is the real implementation."""

    def move_to(self, x: int, y: int) -> None: ...
    def button_down(self) -> None: ...
    def button_up(self) -> None: ...
    def position(self) -> Point: ...
    def foreground(self) -> tuple[int, str]: ...
    def focus(self, window: int) -> bool: ...


class State(Enum):
    COUNTDOWN = "Starting"
    PAINTING = "Painting"
    PAUSED = "Paused"
    STOPPED = "Stopped"
    DONE = "Done"


@dataclass(frozen=True, slots=True)
class Progress:
    """done is the completed stroke count and the index to resume from."""

    state: State
    done: int
    total: int
    message: str = ""


class _Stop(Exception):
    pass


class _Pause(Exception):
    pass


class Painter:
    """One pass through a plan. run() blocks; call pause() and stop() from another thread."""

    def __init__(
        self,
        screen: Screen,
        layout: Layout,
        plan: Plan,
        timings: Timings,
        window_title: str,
        *,
        dry_run: bool = True,
        countdown_s: float = 3,
        park: bool = False,
        selected_color: Callable[[], int | None] = lambda: None,
        on_progress: Callable[[Progress], None] = lambda progress: None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """park moves the cursor to the slider afterward to keep it out of screenshots.

        selected_color checks the selected game color; None means it is not visible.
        """
        self._screen = screen
        self._layout = layout
        self._plan = plan
        self._timings = timings
        self._window_title = window_title
        self._dry_run = dry_run
        self._countdown_s = countdown_s
        self._park = park
        self._selected_color = selected_color
        self._on_progress = on_progress
        self._clock = clock
        self._sleep = sleep

        self._stop = threading.Event()
        self._pause = threading.Event()
        self._window = 0
        self._target: Point | None = None  # expected cursor position
        self._arrived = False  # whether a mouse movement command has succeeded
        self._done = 0

    def stop(self) -> None:
        self._stop.set()

    def toggle_pause(self) -> None:
        if self._pause.is_set():
            self._pause.clear()
        else:
            self._pause.set()

    def run(self, start: int = 0) -> Progress:
        """Paint from stroke start to the end or until stopped."""
        self._done = start
        try:
            self._wait_for_start()
            self._paint_all()
            return self._report(State.DONE)
        except _Stop as reason:
            return self._report(State.STOPPED, str(reason))
        except OSError as error:
            return self._report(State.STOPPED, f"Windows error: {error}")
        finally:
            self._release()

    # --- Painting flow ---

    def _wait_for_start(self) -> None:
        if self._countdown_s:
            self._report(State.COUNTDOWN, f"Starting in {self._countdown_s:g} s")
            self._idle(self._countdown_s)
        self._window, title = self._screen.foreground()
        if title != self._window_title:
            raise _Stop(f'Active window is "{title}"; expected "{self._window_title}"')

    def _paint_all(self) -> None:
        strokes = self._plan.strokes
        brush, color = None, None
        while self._done < len(strokes):
            stroke = strokes[self._done]
            try:
                if stroke.brush != brush:
                    self._click(self._layout.sliders[stroke.brush], self._timings.size_ms)
                    brush = stroke.brush
                if stroke.color != color:
                    self._pick_color(stroke.color)
                    color = stroke.color
                self._draw(stroke)
            except _Pause:
                self._wait_for_resume()
                # The user may have changed the color or size while paused.
                brush, color = None, None
                continue
            self._done += 1
            self._report(State.PAINTING)
        while self._park:
            try:
                self._travel(self._layout.sliders[0])
                return
            except _Pause:
                self._wait_for_resume()

    def _pick_color(self, color: int) -> None:
        """Click and verify selection to avoid painting with the old color after a missed click."""
        for _ in range(_PICK_ATTEMPTS):
            self._click(self._layout.cells[color], self._timings.color_ms)
            if self._dry_run or self._selected_color() in (None, color):
                return
        raise _Stop(
            f"The game is not selecting the color: row {color // 4 + 1}, column {color % 4 + 1}. "
            "Repeat Color calibration"
        )

    def _click(self, point: Point, settle_ms: float) -> None:
        self._travel(point)
        self._press()
        self._wait(self._timings.click_ms)
        self._release()
        self._wait(settle_ms)

    def _draw(self, stroke: Stroke) -> None:
        points = stroke.points
        self._travel(points[0])
        self._press()
        self._wait(self._timings.press_ms)
        if len(points) == 1:
            # The game may ignore a stationary click, so move slightly.
            x, y = points[0]
            side = 1 if self._layout.zone_at(x + 1, y) == "canvas" else -1
            points = ((x, y), (x + side, y))
        self._drag(points)
        self._wait(self._timings.release_ms)
        self._release()

    def _travel(self, point: Point) -> None:
        """Move without pressing; the delay lets the game register the new location."""
        if self._target and self._on_canvas(self._target) and self._on_canvas(point):
            self._glide(self._target, point)
        self._move(point)
        self._wait(self._timings.gap_ms)

    def _glide(self, start: Point, end: Point) -> None:
        """Move smoothly to the next stroke instead of jumping."""
        distance = math.dist(start, end)
        steps = math.ceil(distance / (TRAVEL_PX_S * _STEP_S))
        began = self._clock()
        for step in range(1, steps + 1):
            share = step / steps
            self._move((
                round(start[0] + (end[0] - start[0]) * share),
                round(start[1] + (end[1] - start[1]) * share),
            ))
            self._wait_until(began + distance * share / TRAVEL_PX_S)

    def _on_canvas(self, point: Point) -> bool:
        return self._layout.zone_at(*point) == "canvas"

    def _drag(self, points: tuple[Point, ...]) -> None:
        zone = self._layout.zone_at(*points[0])
        speed = self._timings.speed_px_s
        arrival = self._clock()  # when the cursor should reach the segment start
        for number, (start, end) in enumerate(pairwise(points)):
            if number:
                # Let the game register the vertex so it does not cut the corner.
                arrival += self._timings.corner_ms / 1000
                self._wait_until(arrival)
            distance = math.dist(start, end)
            steps = max(1, math.ceil(distance / (speed * _STEP_S)))
            for step in range(1, steps + 1):
                share = step / steps
                point = (
                    round(start[0] + (end[0] - start[0]) * share),
                    round(start[1] + (end[1] - start[1]) * share),
                )
                if self._layout.zone_at(*point) != zone:
                    raise _Stop(f"Stroke leaves the allowed zone: {point}")
                self._move(point)
                self._wait_until(arrival + distance * share / speed)
            # Even when behind schedule, do not skip the vertex.
            arrival = max(arrival + distance / speed, self._clock())

    # --- Mouse ---

    def _move(self, point: Point) -> None:
        self._check()
        before = self._screen.position()
        self._screen.move_to(*point)
        self._target = point
        if not self._arrived and before != point:
            self._idle(0.05)
            if self._screen.position() == before:
                raise _Stop(
                    "Windows blocked mouse movement. If the game is running as "
                    "administrator, restart it without administrator privileges"
                )
            self._arrived = True

    def _press(self) -> None:
        """Final check immediately before pressing: the cursor must be in an allowed zone."""
        self._check()
        if self._layout.zone_at(*self._target) is None:
            raise _Stop(f"Click outside the allowed zones: {self._target}")
        if not self._dry_run:
            self._screen.button_down()

    def _release(self) -> None:
        if not self._dry_run:
            self._screen.button_up()

    # --- Waiting and safety ---

    def _wait(self, milliseconds: float) -> None:
        self._wait_until(self._clock() + milliseconds / 1000)

    def _wait_until(self, deadline: float) -> None:
        while True:
            self._check()
            left = deadline - self._clock()
            if left <= 0:
                return
            self._sleep(min(left, _CHECK_S))

    def _idle(self, seconds: float) -> None:
        """Wait while allowing the user to move the mouse freely."""
        deadline = self._clock() + seconds
        while (left := deadline - self._clock()) > 0:
            if self._stop.is_set():
                raise _Stop("Stopped by F10")
            self._sleep(min(left, _CHECK_S))

    def _check(self) -> None:
        if self._stop.is_set():
            raise _Stop("Stopped by F10")
        if self._screen.foreground()[0] != self._window:
            raise _Stop("The game window lost focus")
        if max(map(abs, self._screen.position())) <= _CORNER_PX:
            raise _Stop("The cursor is in the top-left corner of the screen")
        if self._target and self._moved_by_user():
            raise _Stop("The mouse was moved manually")
        if self._pause.is_set():
            raise _Pause

    def _moved_by_user(self) -> bool:
        # Windows does not move the cursor instantly, so check again.
        for _ in range(4):
            if math.dist(self._screen.position(), self._target) <= _TOLERANCE_PX:
                return False
            self._sleep(0.005)
        return True

    def _wait_for_resume(self) -> None:
        self._release()
        self._target = None
        self._report(State.PAUSED, "F8 — Resume, F10 — Stop")
        while True:
            while self._pause.is_set():
                self._idle(0.05)
            if self._screen.focus(self._window):
                break
            self._pause.set()
            self._report(State.PAUSED, "Could not return to the game. Open its window and press F8")
        self._idle(_REFOCUS_S)
        self._report(State.PAINTING)

    def _report(self, state: State, message: str = "") -> Progress:
        progress = Progress(state, self._done, len(self._plan.strokes), message)
        self._on_progress(progress)
        return progress
