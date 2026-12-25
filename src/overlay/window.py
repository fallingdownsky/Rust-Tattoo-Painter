"""Transparent Win32 overlay: window creation, image display, and message loop."""

from __future__ import annotations

import ctypes
import itertools
import sys
from collections.abc import Callable
from ctypes import wintypes

import numpy as np

WM_CLOSE, WM_HOTKEY = 0x0010, 0x0312

# Standard Windows cursors. Resize: horizontal, down-right, vertical, down-left.
CURSOR_MOVE, CURSOR_TURN = 32646, 32649
CURSORS_STRETCH = (32644, 32642, 32645, 32643)

_LRESULT = ctypes.c_ssize_t
_EX_TOPMOST, _EX_TRANSPARENT, _EX_TOOLWINDOW = 0x0008, 0x0020, 0x0080
_EX_LAYERED, _EX_NOACTIVATE = 0x0008_0000, 0x0800_0000
_WS_POPUP = 0x8000_0000
_SW_SHOWNOACTIVATE, _SW_SHOW = 4, 5
_SWP_NOSIZE, _SWP_NOZORDER, _SWP_NOACTIVATE = 0x0001, 0x0004, 0x0010
_ULW_ALPHA, _AC_SRC_ALPHA = 2, 1
_MOD_NOREPEAT = 0x4000

_class_numbers = itertools.count(1)

# True means the message was handled; otherwise, Windows receives it.
Handler = Callable[[int, int, int], bool]


class _WindowClass(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", ctypes.c_void_p),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HANDLE),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HANDLE),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HANDLE),
    ]


class _BlendFunction(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def _load_api():
    """Load user32, gdi32, and kernel32 with types to prevent truncating 64-bit handles."""
    if sys.platform != "win32":
        raise OSError("The overlay only works on Windows")
    message = ctypes.POINTER(wintypes.MSG)
    point = ctypes.POINTER(wintypes.POINT)
    size = ctypes.POINTER(wintypes.SIZE)
    prototypes = {
        "user32": {
            "DefWindowProcW": (
                _LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
            ),
            "RegisterClassExW": (wintypes.ATOM, ctypes.POINTER(_WindowClass)),
            "UnregisterClassW": (wintypes.BOOL, wintypes.LPCWSTR, wintypes.HINSTANCE),
            "CreateWindowExW": (
                wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
            ),
            "DestroyWindow": (wintypes.BOOL, wintypes.HWND),
            "ShowWindow": (wintypes.BOOL, wintypes.HWND, ctypes.c_int),
            "SetForegroundWindow": (wintypes.BOOL, wintypes.HWND),
            "SetWindowPos": (
                wintypes.BOOL, wintypes.HWND, wintypes.HWND,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
            ),
            "GetMessageW": (ctypes.c_int, message, wintypes.HWND, wintypes.UINT, wintypes.UINT),
            "PeekMessageW": (
                wintypes.BOOL, message, wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
            ),
            "TranslateMessage": (wintypes.BOOL, message),
            "DispatchMessageW": (_LRESULT, message),
            "PostMessageW": (
                wintypes.BOOL, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
            ),
            "PostQuitMessage": (None, ctypes.c_int),
            "SetCapture": (wintypes.HWND, wintypes.HWND),
            "ReleaseCapture": (wintypes.BOOL,),
            "GetCursorPos": (wintypes.BOOL, point),
            "GetKeyState": (wintypes.SHORT, ctypes.c_int),
            "RegisterHotKey": (
                wintypes.BOOL, wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT,
            ),
            "UnregisterHotKey": (wintypes.BOOL, wintypes.HWND, ctypes.c_int),
            "LoadCursorW": (wintypes.HANDLE, wintypes.HINSTANCE, ctypes.c_void_p),
            "SetCursor": (wintypes.HANDLE, wintypes.HANDLE),
            "GetDC": (wintypes.HDC, wintypes.HWND),
            "ReleaseDC": (ctypes.c_int, wintypes.HWND, wintypes.HDC),
            "UpdateLayeredWindow": (
                wintypes.BOOL, wintypes.HWND, wintypes.HDC, point, size, wintypes.HDC, point,
                wintypes.COLORREF, ctypes.POINTER(_BlendFunction), wintypes.DWORD,
            ),
        },
        "gdi32": {
            "CreateCompatibleDC": (wintypes.HDC, wintypes.HDC),
            "DeleteDC": (wintypes.BOOL, wintypes.HDC),
            "CreateDIBSection": (
                wintypes.HBITMAP, wintypes.HDC, ctypes.POINTER(_BitmapInfoHeader), wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
            ),
            "SelectObject": (wintypes.HGDIOBJ, wintypes.HDC, wintypes.HGDIOBJ),
            "DeleteObject": (wintypes.BOOL, wintypes.HGDIOBJ),
        },
        "kernel32": {"GetModuleHandleW": (wintypes.HMODULE, wintypes.LPCWSTR)},
    }
    libraries = []
    for name, functions in prototypes.items():
        library = ctypes.WinDLL(name, use_last_error=True)
        for function, (result, *arguments) in functions.items():
            getattr(library, function).restype = result
            getattr(library, function).argtypes = arguments
        libraries.append(library)
    return libraries


class LayeredWindow:
    """Call all methods except post_close from the thread that created the window."""

    def __init__(self, handler: Handler, *, click_through: bool = False) -> None:
        self._user32, self._gdi32, kernel32 = _load_api()
        self._handler = handler
        self._click_through = click_through
        self._error: Exception | None = None
        self._hotkeys: list[int] = []

        procedure = ctypes.WINFUNCTYPE(
            _LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        )
        # Keep the callback alive for the window lifetime so Windows can safely call it.
        self._procedure = procedure(self._dispatch)
        self._instance = kernel32.GetModuleHandleW(None)
        self._class_name = f"RustTattooOverlay{next(_class_numbers)}"
        window_class = _WindowClass(
            cbSize=ctypes.sizeof(_WindowClass),
            lpfnWndProc=ctypes.cast(self._procedure, ctypes.c_void_p).value,
            hInstance=self._instance,
            hCursor=self._user32.LoadCursorW(None, CURSOR_MOVE),
            lpszClassName=self._class_name,
        )
        if not self._user32.RegisterClassExW(ctypes.byref(window_class)):
            raise ctypes.WinError(ctypes.get_last_error())

        style = _EX_LAYERED | _EX_TOPMOST | _EX_TOOLWINDOW
        if click_through:
            style |= _EX_TRANSPARENT | _EX_NOACTIVATE
        self._handle = self._user32.CreateWindowExW(
            style, self._class_name, "Tattoo placement", _WS_POPUP,
            0, 0, 1, 1, None, None, self._instance, None,
        )
        if not self._handle:
            error = ctypes.WinError(ctypes.get_last_error())
            self._user32.UnregisterClassW(self._class_name, self._instance)
            raise error

    # --- Display ---

    def show(self) -> None:
        if self._click_through:
            self._user32.ShowWindow(self._handle, _SW_SHOWNOACTIVATE)
        else:
            self._user32.ShowWindow(self._handle, _SW_SHOW)
            self._user32.SetForegroundWindow(self._handle)

    def draw(self, pixels: np.ndarray, left: int, top: int) -> None:
        """Display premultiplied BGRA; use the image dimensions for the window size."""
        height, width = pixels.shape[:2]
        user32, gdi32 = self._user32, self._gdi32
        header = _BitmapInfoHeader(
            biSize=ctypes.sizeof(_BitmapInfoHeader),
            biWidth=width, biHeight=-height,  # negative: rows run from top to bottom
            biPlanes=1, biBitCount=32,
        )
        bits = ctypes.c_void_p()
        screen_dc = user32.GetDC(None)
        memory_dc = gdi32.CreateCompatibleDC(screen_dc)
        bitmap = gdi32.CreateDIBSection(
            memory_dc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0
        )
        try:
            if not bitmap:
                raise OSError("Windows could not allocate memory for the overlay image")
            data = pixels.tobytes()
            ctypes.memmove(bits, data, len(data))
            previous = gdi32.SelectObject(memory_dc, bitmap)
            blend = _BlendFunction(0, 0, 255, _AC_SRC_ALPHA)
            drawn = user32.UpdateLayeredWindow(
                self._handle, screen_dc,
                ctypes.byref(wintypes.POINT(left, top)), ctypes.byref(wintypes.SIZE(width, height)),
                memory_dc, ctypes.byref(wintypes.POINT(0, 0)),
                0, ctypes.byref(blend), _ULW_ALPHA,
            )
            error = ctypes.get_last_error()
            gdi32.SelectObject(memory_dc, previous)
            if not drawn:
                raise ctypes.WinError(error)
        finally:
            if bitmap:
                gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(memory_dc)
            user32.ReleaseDC(None, screen_dc)

    def move(self, left: int, top: int) -> None:
        flags = _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE
        self._user32.SetWindowPos(self._handle, None, left, top, 0, 0, flags)

    # --- Mouse and keyboard ---

    def cursor(self) -> tuple[int, int]:
        point = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(point))
        return point.x, point.y

    def set_cursor(self, number: int) -> None:
        self._user32.SetCursor(self._user32.LoadCursorW(None, number))

    def key_is_down(self, key: int) -> bool:
        return self._user32.GetKeyState(key) < 0

    def capture_mouse(self) -> None:
        self._user32.SetCapture(self._handle)

    def release_mouse(self) -> None:
        self._user32.ReleaseCapture()

    def grab_key(self, key: int) -> None:
        """Receive the key as WM_HOTKEY even when another window is active."""
        if self._user32.RegisterHotKey(self._handle, key, _MOD_NOREPEAT, key):
            self._hotkeys.append(key)

    # --- Window lifecycle ---

    def run(self, on_idle: Callable[[], None] = lambda: None) -> None:
        """Process messages until quit(); call on_idle when the queue is empty."""
        message = wintypes.MSG()
        while (result := self._user32.GetMessageW(ctypes.byref(message), None, 0, 0)) != 0:
            if result == -1:
                raise ctypes.WinError(ctypes.get_last_error())
            self._user32.TranslateMessage(ctypes.byref(message))
            self._user32.DispatchMessageW(ctypes.byref(message))
            if not self._user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0):
                on_idle()
        if self._error:
            raise self._error

    def quit(self) -> None:
        self._user32.PostQuitMessage(0)

    def post_close(self) -> None:
        """Request that the window close; safe to call from any thread."""
        self._user32.PostMessageW(self._handle, WM_CLOSE, 0, 0)

    def destroy(self) -> None:
        for key in self._hotkeys:
            self._user32.UnregisterHotKey(self._handle, key)
        self._user32.DestroyWindow(self._handle)
        self._user32.UnregisterClassW(self._class_name, self._instance)

    def _dispatch(self, window, message, wparam, lparam):
        # Exceptions inside a ctypes callback would otherwise be silently lost.
        try:
            if self._handler(message, wparam, lparam):
                return 0
        except Exception as error:
            self._error = error
            self._user32.PostQuitMessage(1)
            return 0
        return self._user32.DefWindowProcW(window, message, wparam, lparam)
