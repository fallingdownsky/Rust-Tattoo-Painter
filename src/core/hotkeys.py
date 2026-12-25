"""Global RegisterHotKey hotkeys with a message loop in a dedicated thread."""

from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Callable, Mapping
from ctypes import wintypes

VK_F6, VK_F8, VK_F9, VK_F10 = 0x75, 0x77, 0x78, 0x79
KEY_NAMES = {VK_F6: "F6", VK_F8: "F8", VK_F9: "F9", VK_F10: "F10"}

_WM_HOTKEY, _WM_QUIT = 0x0312, 0x0012
_MOD_NOREPEAT = 0x4000


class HotkeyError(RuntimeError):
    """Another program has already registered the hotkey."""


class Hotkeys:
    """with Hotkeys({VK_F10: stop}): ... — handlers run in the hotkey thread.

    Keep handlers short: other hotkeys wait until the current handler finishes.
    """

    def __init__(self, handlers: Mapping[int, Callable[[], None]]) -> None:
        if sys.platform != "win32":
            raise OSError("Global hotkeys are only supported on Windows")
        self._handlers = dict(handlers)
        self._ready = threading.Event()
        self._error: str | None = None
        self._thread_id = 0
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)

    def __enter__(self) -> Hotkeys:
        self._thread.start()
        self._ready.wait()
        if self._error:
            self._thread.join()
            raise HotkeyError(self._error)
        return self

    def __exit__(self, *exc: object) -> None:
        user32 = ctypes.WinDLL("user32")
        user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
        self._thread.join(timeout=2)

    def _run(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.RegisterHotKey.argtypes = (
            wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT,
        )
        user32.GetMessageW.argtypes = (
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
        )
        self._thread_id = ctypes.WinDLL("kernel32").GetCurrentThreadId()
        message = wintypes.MSG()
        # Create the message queue so WM_QUIT is not lost.
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)

        registered = []
        try:
            for key in self._handlers:
                if not user32.RegisterHotKey(None, key, _MOD_NOREPEAT, key):
                    name = KEY_NAMES.get(key, hex(key))
                    self._error = f"Hotkey {name} is used by another program. Close it and try again"
                    return
                registered.append(key)
            self._ready.set()
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == _WM_HOTKEY and message.wParam in self._handlers:
                    self._handlers[message.wParam]()
        finally:
            for key in registered:
                user32.UnregisterHotKey(None, key)
            self._ready.set()
