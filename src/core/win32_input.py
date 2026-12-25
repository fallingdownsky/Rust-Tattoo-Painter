"""Mouse, foreground window, and screen capture via Win32.

Never open the game process: identify its window only by title.
This module imports on any system, but its functions work only on Windows.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes

from PIL import Image, ImageGrab

from src.core.planner import Rect

_INPUT_MOUSE = 0
_MOVE, _LEFT_DOWN, _LEFT_UP = 0x0001, 0x0002, 0x0004
_VIRTUAL_DESK, _ABSOLUTE = 0x4000, 0x8000
_PER_MONITOR_V2 = -4
_ERROR_ACCESS_DENIED = 5
_GA_ROOT = 2  # top-level window rather than a child control
VK_LEFT_BUTTON = 0x01


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MouseInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _InputUnion)]


def _load_user32():
    if sys.platform != "win32":
        raise OSError("Mouse control is only supported on Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT
    user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user32.IsWindow.argtypes = (wintypes.HWND,)
    user32.IsIconic.argtypes = (wintypes.HWND,)
    user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
    user32.WindowFromPoint.argtypes = (wintypes.POINT,)
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
    user32.GetAncestor.restype = wintypes.HWND
    user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
    user32.FindWindowW.restype = wintypes.HWND
    user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
    user32.GetAsyncKeyState.restype = wintypes.SHORT
    user32.SetProcessDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
    return user32


def enable_dpi_awareness() -> None:
    """Call once at startup before creating windows to avoid scaled coordinates."""
    user32 = _load_user32()
    if not user32.SetProcessDpiAwarenessContext(_PER_MONITOR_V2):
        error = ctypes.get_last_error()
        # Access denied: the mode was already set, for example by the python.exe manifest.
        if error != _ERROR_ACCESS_DENIED:
            raise ctypes.WinError(error)


def to_absolute(x: int, y: int, desk: Rect) -> tuple[int, int]:
    """Virtual desktop pixel -> SendInput coordinates in the 0–65535 range.

    Use the pixel center so Windows rounding does not shift to an adjacent pixel.
    """
    return (
        ((x - desk.left) * 65536 + 32768) // desk.width,
        ((y - desk.top) * 65536 + 32768) // desk.height,
    )


def grab_screen(area: Rect) -> Image.Image:
    """Capture a screen region without the mouse cursor."""
    box = (area.left, area.top, area.right, area.bottom)
    return ImageGrab.grab(box, all_screens=True).convert("RGB")


class Win32Screen:
    """Mouse and windows. Only painter presses the button, after checking allowed zones."""

    def __init__(self) -> None:
        self._user32 = _load_user32()

    def desk(self) -> Rect:
        """All monitors combined; the top-left corner may have negative coordinates."""
        left, top, width, height = (self._user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        return Rect(left, top, left + width, top + height)

    def move_to(self, x: int, y: int) -> None:
        dx, dy = to_absolute(x, y, self.desk())
        self._send(_MOVE | _ABSOLUTE | _VIRTUAL_DESK, dx, dy)

    def button_down(self) -> None:
        self._send(_LEFT_DOWN)

    def button_up(self) -> None:
        self._send(_LEFT_UP)

    def position(self) -> tuple[int, int]:
        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            raise ctypes.WinError(ctypes.get_last_error())
        return point.x, point.y

    def key_is_down(self, key: int) -> bool:
        return bool(self._user32.GetAsyncKeyState(key) & 0x8000)

    def foreground(self) -> tuple[int, str]:
        """Handle and title of the foreground window."""
        window = self._user32.GetForegroundWindow() or 0
        return window, self._title(window)

    def window_at(self, x: int, y: int) -> str:
        """Title of the window under a screen point."""
        window = self._user32.WindowFromPoint(wintypes.POINT(x, y))
        return self._title(self._user32.GetAncestor(window, _GA_ROOT))

    def _title(self, window: int | None) -> str:
        title = ctypes.create_unicode_buffer(256)
        self._user32.GetWindowTextW(window, title, len(title))
        return title.value

    def find_window(self, title: str) -> int:
        """Handle of the window with this exact title, or 0."""
        return self._user32.FindWindowW(None, title) or 0

    def client_area(self, window: int) -> Rect:
        """Window client area in screen coordinates, excluding the title bar and border."""
        size, corner = wintypes.RECT(), wintypes.POINT(0, 0)
        if not (
            self._user32.GetClientRect(window, ctypes.byref(size))
            and self._user32.ClientToScreen(window, ctypes.byref(corner))
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return Rect(corner.x, corner.y, corner.x + size.right, corner.y + size.bottom)

    def focus(self, window: int) -> bool:
        """Bring the window to the foreground; False if minimized or blocked by Windows."""
        if not self._user32.IsWindow(window) or self._user32.IsIconic(window):
            return False
        self._user32.SetForegroundWindow(window)
        for _ in range(20):
            if self.foreground()[0] == window:
                return True
            time.sleep(0.05)
        return False

    def _send(self, flags: int, dx: int = 0, dy: int = 0) -> None:
        event = _Input(_INPUT_MOUSE, _InputUnion(_MouseInput(dx, dy, 0, flags, 0, 0)))
        if self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_Input)) != 1:
            raise ctypes.WinError(ctypes.get_last_error())
