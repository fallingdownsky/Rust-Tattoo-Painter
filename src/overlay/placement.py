"""Overlay for positioning an image over the game and outlining it while drawing."""

from __future__ import annotations

import ctypes
import threading

import numpy as np
from PIL import Image

from src.core.palette import Palette
from src.core.planner import Placement, PlanSettings
from src.overlay import render, transform
from src.overlay.window import (
    CURSOR_MOVE, CURSOR_TURN, CURSORS_STRETCH, WM_CLOSE, WM_HOTKEY, LayeredWindow,
)

HELP = (
    "Drag handles: resize. Inside the frame: move; outside: rotate. "
    "Arrows: resize; Shift + arrows: move. [ ]: opacity. Tab: 32 colors. "
    "Enter: save; Esc: cancel"
)

_WM_KEYDOWN, _WM_SYSKEYDOWN, _WM_SYSKEYUP = 0x0100, 0x0104, 0x0105
_WM_MOUSEMOVE, _WM_LBUTTONDOWN, _WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
_WM_MOUSEWHEEL, _WM_CAPTURECHANGED, _WM_DPICHANGED = 0x020A, 0x0215, 0x02E0
_WM_SETCURSOR = 0x0020
_MK_SHIFT, _MK_CONTROL = 0x0004, 0x0008
_VK_TAB, _VK_ENTER, _VK_SHIFT, _VK_ALT, _VK_ESCAPE = 0x09, 0x0D, 0x10, 0x12, 0x1B
_VK_Q, _VK_E = 0x51, 0x45
_ARROWS = {0x25: (-1, 0), 0x26: (0, -1), 0x27: (1, 0), 0x28: (0, 1)}
# Use physical bracket keys: other keyboard layouts have different letters there.
_SCAN_LEFT_BRACKET, _SCAN_RIGHT_BRACKET = 0x1A, 0x1B
_WAS_DOWN = 1 << 30  # lParam bit: the key is held down; this is auto-repeat

_TURN, _FAST_TURN, _WHEEL_TURN = 1, 15, 2  # degrees
_OPACITY_STEP = 0.05
_ARROW_ZOOM = 0.2  # wheel notches, about 1%
_MARGIN = 56  # space around the image for handles and rotation
_DRAFT_SIDE = 900  # use a smaller image while dragging to keep the frame responsive


class PlacementOverlay:
    """run() shows the window and waits for Enter or Esc; call it in a separate thread."""

    def __init__(
        self,
        image: Image.Image,
        placement: Placement,
        palette: Palette,
        settings: PlanSettings,
        *,
        opacity: float,
        lock_aspect: bool,
    ) -> None:
        self.opacity = opacity
        self._image = image.convert("RGBA")
        # The overlay never exceeds this size; large photos would slow down rotation.
        self._image.thumbnail((transform.MAX_SIDE, transform.MAX_SIDE))
        self._draft = self._image.copy()
        self._draft.thumbnail((_DRAFT_SIDE, _DRAFT_SIDE))
        self._placement = placement
        self._palette = palette
        self._settings = settings
        self._lock_aspect = lock_aspect

        self._as_palette = False
        self._table: np.ndarray | None = None
        self._dirty = True
        self._corner = (0, 0)  # top-left corner of the window
        self._grip: transform.Handle | str | None = None  # current drag target
        self._pressed = (0, 0)  # mouse position at the start of the drag
        self._origin = placement  # image placement at the start of the drag
        self._accepted = False
        self._closing = threading.Event()
        self._window: LayeredWindow | None = None

    def run(self) -> Placement | None:
        """Return the new placement, or None if cancelled."""
        self._window = window = LayeredWindow(self._handle)
        try:
            # Otherwise, Esc without focus would reach the game and close the editor.
            window.grab_key(_VK_ENTER)
            window.grab_key(_VK_ESCAPE)
            self._refresh()
            window.show()
            if self._closing.is_set():
                return None
            window.run(self._refresh)
        finally:
            window.destroy()
        return self._placement if self._accepted else None

    def close(self) -> None:
        """Cancel from another thread."""
        self._closing.set()
        if self._window:
            self._window.post_close()

    # --- Image ---

    def _refresh(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        image = self._draft if self._grip else self._image
        pixels, area = render.placed_pixels(image, self._placement, _MARGIN)
        if self._as_palette:
            if self._table is None:
                self._table = render.color_table(self._palette)
            pixels = render.as_palette(pixels, self._table, self._settings)
        layered = render.to_layered(pixels, self.opacity)
        self._corner = (area.left, area.top)
        self._window.draw(render.with_controls(layered, area, self._placement), *self._corner)

    def _change(self, placement: Placement) -> None:
        self._placement = placement
        self._dirty = True

    # --- Windows messages ---

    def _handle(self, message: int, wparam: int, lparam: int) -> bool:
        if message == _WM_LBUTTONDOWN:
            self._pressed, self._origin = self._window.cursor(), self._placement
            self._grip = transform.grip_at(self._placement, *self._pressed)
            self._window.capture_mouse()
        elif message == _WM_MOUSEMOVE and self._grip:
            self._drag_to(self._window.cursor(), shift=bool(wparam & _MK_SHIFT))
        elif message == _WM_LBUTTONUP:
            self._drop()
            self._window.release_mouse()
        elif message == _WM_CAPTURECHANGED:
            self._drop()
        elif message == _WM_SETCURSOR:
            self._window.set_cursor(self._cursor())
        elif message == _WM_MOUSEWHEEL:
            if not self._grip:
                notches = ctypes.c_short(wparam >> 16 & 0xFFFF).value / 120
                self._wheel(notches, wparam & 0xFFFF)
        elif message == WM_HOTKEY:
            self._finish(accepted=wparam == _VK_ENTER)
        elif message in (_WM_KEYDOWN, _WM_SYSKEYDOWN, _WM_SYSKEYUP) and wparam == _VK_ALT:
            pass  # otherwise, Alt opens the system menu and freezes the window
        elif message == _WM_KEYDOWN:
            return self._key(wparam, lparam)
        elif message == WM_CLOSE:
            self._finish(accepted=False)
        elif message != _WM_DPICHANGED:  # only this code controls the window size
            return False
        return True

    def _drag_to(self, cursor: tuple[int, int], shift: bool) -> None:
        """Calculate size and rotation from the drag origin to avoid accumulated errors."""
        dx, dy = cursor[0] - self._pressed[0], cursor[1] - self._pressed[1]
        if self._grip == transform.MOVE:
            self._pressed = cursor
            self._shift(dx, dy)
        elif self._grip == transform.TURN:
            self._change(transform.turn(self._origin, self._pressed, cursor, snap=shift))
        else:
            self._change(transform.stretch(
                self._origin, self._grip, dx, dy,
                lock=self._lock_aspect != shift, centered=self._window.key_is_down(_VK_ALT),
            ))

    def _shift(self, dx: int, dy: int) -> None:
        # Whole-pixel shifts do not change the image, so move only the window.
        self._placement = transform.move(self._placement, dx, dy)
        self._corner = (self._corner[0] + dx, self._corner[1] + dy)
        self._window.move(*self._corner)

    def _drop(self) -> None:
        """Mouse released: restore full image quality."""
        if self._grip:
            self._grip, self._dirty = None, True

    def _cursor(self) -> int:
        grip = self._grip or transform.grip_at(self._placement, *self._window.cursor())
        if grip == transform.MOVE:
            return CURSOR_MOVE
        if grip == transform.TURN:
            return CURSOR_TURN
        return CURSORS_STRETCH[transform.stretch_direction(self._placement, grip)]

    def _wheel(self, notches: float, keys: int) -> None:
        if self._window.key_is_down(_VK_ALT):
            self._change(transform.rotate(self._placement, notches * _WHEEL_TURN))
            return
        axis = "width" if keys & _MK_SHIFT else "height" if keys & _MK_CONTROL else "both"
        self._change(transform.zoom(self._placement, notches, axis, self._lock_aspect))

    def _key(self, key: int, lparam: int) -> bool:
        scan = lparam >> 16 & 0xFF
        if key in (_VK_Q, _VK_E):
            step = _FAST_TURN if self._window.key_is_down(_VK_SHIFT) else _TURN
            self._change(transform.rotate(self._placement, step if key == _VK_E else -step))
        elif key in _ARROWS and not self._grip:
            dx, dy = _ARROWS[key]
            if self._window.key_is_down(_VK_SHIFT):
                self._shift(dx, dy)
            else:  # right and up enlarge; left and down shrink
                self._change(transform.zoom(self._placement, (dx - dy) * _ARROW_ZOOM))
        elif scan in (_SCAN_LEFT_BRACKET, _SCAN_RIGHT_BRACKET):
            step = _OPACITY_STEP if scan == _SCAN_RIGHT_BRACKET else -_OPACITY_STEP
            self.opacity = transform.change_opacity(self.opacity, step)
            self._dirty = True
        elif key == _VK_TAB and not lparam & _WAS_DOWN:
            self._as_palette = not self._as_palette
            self._dirty = True
        elif key in (_VK_ENTER, _VK_ESCAPE) and not lparam & _WAS_DOWN:
            # Reached if another program has registered the global hotkey.
            self._finish(accepted=key == _VK_ENTER)
        else:
            return False
        return True

    def _finish(self, accepted: bool) -> None:
        self._accepted = accepted
        self._window.quit()


class OutlineOverlay:
    """with OutlineOverlay(placement): ... displays a click-through outline."""

    def __init__(self, placement: Placement) -> None:
        self._placement = placement
        self._window: LayeredWindow | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="outline", daemon=True)

    def __enter__(self) -> OutlineOverlay:
        self._thread.start()
        self._ready.wait(2)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._window:
            self._window.post_close()
        self._thread.join(2)

    def _run(self) -> None:
        window = None
        try:
            window = LayeredWindow(self._handle, click_through=True)
            area = transform.bounds(self._placement)
            empty = np.zeros((area.height, area.width, 4), dtype=np.uint8)
            pixels = render.with_frame(empty, area, self._placement)
            window.draw(render.to_layered(pixels, 0.8, catch_mouse=False), area.left, area.top)
            window.show()
            self._window = window
            self._ready.set()
            window.run()
        finally:
            self._ready.set()
            if window:
                self._window = None
                window.destroy()

    def _handle(self, message: int, wparam: int, lparam: int) -> bool:
        if message == WM_CLOSE:
            self._window.quit()
            return True
        return False
