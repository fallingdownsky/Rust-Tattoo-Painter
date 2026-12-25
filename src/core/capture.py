"""Wait for the user to point to a screen location with a click or F6."""

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from typing import Protocol

from src.config import Point
from src.core.win32_input import VK_LEFT_BUTTON


class Cancelled(Exception):
    """The user canceled the action."""


class Pointer(Protocol):
    def position(self) -> Point: ...
    def key_is_down(self, key: int) -> bool: ...
    def foreground(self) -> tuple[int, str]: ...
    def window_at(self, x: int, y: int) -> str: ...


def wait_point(
    screen: Pointer,
    title: str,
    points: queue.Queue[Point | None],
    click: bool,
    on_wrong_window: Callable[[str], None],
) -> Point:
    """Return a queued point (F6) or click location, only within the window named title.

    F6 checks the window under the cursor without requiring focus: clicking the game
    to focus it would leave a mark. None in the queue means cancellation.
    """
    was_down = True  # ignore a click carried over from the previous step
    while True:
        point, window = None, ""
        try:
            point = points.get_nowait()
            if point is None:
                raise Cancelled
            window = screen.window_at(*point)
        except queue.Empty:
            down = screen.key_is_down(VK_LEFT_BUTTON)
            if click and down and not was_down:
                point = screen.position()
                time.sleep(0.05)  # allow the click to focus the window
                window = screen.foreground()[1]
            was_down = down
        if point:
            if window == title:
                return point
            on_wrong_window(window)
        time.sleep(0.005)
