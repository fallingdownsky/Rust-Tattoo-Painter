"""Small UI components with a consistent style."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

BACKGROUND, CARD, BORDER = "#0D1117", "#1A1C23", "#2D313B"
TEXT, MUTED, ACCENT = "#E6EDF3", "#8B949E", "#58A6FF"
WARNING, ERROR = "#E3A33C", "#F47067"


def card(title: str, *controls: ft.Control) -> ft.Container:
    heading = ft.Text(title, size=13, weight=ft.FontWeight.W_600, color=TEXT)
    return ft.Container(
        content=ft.Column([heading, *controls], spacing=8),
        bgcolor=CARD,
        border=ft.Border.all(1, BORDER),
        border_radius=8,
        padding=12,
    )


def note(text: str) -> ft.Text:
    return ft.Text(text, size=12, color=MUTED)


class LabeledSlider:
    """A value label and slider; on_commit is called when the slider is released."""

    def __init__(
        self, title: str, low: float, high: float, step: float, unit: str,
        on_commit: Callable[[float], None],
    ) -> None:
        self._title, self._unit = title, unit
        self._low, self._high, self._step = low, high, step
        self._on_commit = on_commit
        self._text = note("")
        # No divisions: Flutter animates each step and lags behind the mouse.
        self._slider = ft.Slider(
            min=low, max=high, value=low,
            active_color=ACCENT, on_change=self._preview, on_change_end=self._commit,
        )
        self.control = ft.Column([self._text, self._slider], spacing=0)
        self.show(low)

    def show(self, value: float) -> None:
        # A config.json value may be outside the slider range.
        self._slider.value = min(self._high, max(self._low, value))
        self._label(value)

    def _label(self, value: float) -> None:
        self._text.value = f"{self._title}: {round(value)}{self._unit}"

    def _snap(self, value: float) -> float:
        steps = round((value - self._low) / self._step)
        return min(self._high, self._low + steps * self._step)

    def _preview(self, event: ft.ControlEvent) -> None:
        self._label(self._snap(event.control.value))
        self._text.update()  # label only; otherwise Flet checks the entire page

    def _commit(self, event: ft.ControlEvent) -> None:
        value = self._snap(event.control.value)
        self.show(value)
        self._on_commit(value)


class NumberField:
    """Numeric field; invalid input is highlighted but not applied."""

    def __init__(self, title: str, low: float, on_commit: Callable[[float], None]) -> None:
        self._low = low
        self._on_commit = on_commit
        self.control = ft.TextField(
            label=title, dense=True, text_size=13, border_color=BORDER,
            on_submit=self._commit, on_blur=self._commit,
        )

    def show(self, value: float | None) -> None:
        self.control.value = "" if value is None else f"{value:g}"
        self.control.error = None

    def _commit(self, event: ft.ControlEvent) -> None:
        text = (self.control.value or "").strip().replace(",", ".")
        if not text:
            return
        try:
            value = float(text)
        except ValueError:
            value = float("nan")
        if not self._low <= value <= 100_000:  # also rejects nan
            self.control.error = f"Enter a number of at least {self._low:g}"
            return
        self.control.error = None
        self._on_commit(value)
