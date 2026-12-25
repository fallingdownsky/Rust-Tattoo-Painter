"""Main window. Displays Session state and forwards commands to it."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace

import flet as ft

from src.core.painter import Progress, State
from src.core.planner import TIMING_PRESETS
from src.session import Session
from src.ui.widgets import (
    ACCENT, BACKGROUND, BORDER, CARD, ERROR, MUTED, TEXT, WARNING, LabeledSlider,
    NumberField, card, note,
)

_PROGRESS_INTERVAL_S = 0.2
_MINIMIZE_S = 0.4  # allow the window to minimize and reveal the game

_DELAYS = {
    "color_ms": ("After selecting \"Color\"", 0, 500, 10, " ms"),
    "size_ms": ("After changing \"Size\"", 0, 600, 10, " ms"),
    "press_ms": ("After pressing LMB", 10, 150, 5, " ms"),
    "release_ms": ("Before releasing LMB", 10, 150, 5, " ms"),
    "gap_ms": ("Between strokes", 0, 300, 5, " ms"),
    "corner_ms": ("Pause at line corners", 0, 100, 1, " ms"),
    "speed_px_s": ("Drawing speed", 200, 2500, 50, " px/s"),
}


class App:
    def __init__(self, page: ft.Page, session: Session) -> None:
        self._page = page
        self._session = session
        self._last_progress = 0.0
        self._minimized = False  # restore the window only if we minimized it
        self._picker = ft.FilePicker()
        self._setup_page()
        self._create_controls()
        page.add(self._layout())
        session.listener = self
        session.open()
        self._show()
        page.update()

    # --- Session.Listener: called from background threads ---

    def status(self, text: str, error: bool = False) -> None:
        self._post(self._show_status, text, error)

    def progress(self, progress: Progress) -> None:
        now = time.monotonic()
        if progress.state == State.PAINTING and now - self._last_progress < _PROGRESS_INTERVAL_S:
            return
        self._last_progress = now
        self._post(self._show_progress, progress)

    def changed(self) -> None:
        self._post(self._show)

    def _post(self, show: Callable[..., None], *args: object) -> None:
        """Update Flet only from its event loop."""
        async def task() -> None:
            show(*args)
            self._page.update()

        try:
            self._page.run_task(task)
        except RuntimeError:
            pass  # the window is already closed

    # --- Construction ---

    def _setup_page(self) -> None:
        page = self._page
        page.title = "Rust Tattoo Painter"
        page.theme_mode = ft.ThemeMode.DARK
        page.theme = ft.Theme(color_scheme_seed=ACCENT)
        page.bgcolor = BACKGROUND
        page.padding = 12
        page.window.width, page.window.height = 980, 760
        page.window.min_width, page.window.min_height = 860, 600

    def _create_controls(self) -> None:
        session = self._session
        self._palette_button = self._button("Color", session.calibrate_palette)
        self._slider_button = self._button("Size", session.calibrate_slider)
        self._overlap = LabeledSlider(
            "Row overlap", 20, 80, 5, "%",
            lambda value: session.update(overlap=round(value) / 100),
        )
        self._background = LabeledSlider(
            "Background removal", 0, 100, 5, "",
            lambda value: session.update(background_tolerance=round(value)),
        )
        self._threshold = LabeledSlider(
            "White threshold", 200, 255, 1, "",
            lambda value: session.update(white_threshold=round(value)),
        )
        self._limit = NumberField(
            "Warn if stroke count exceeds", 1,
            lambda value: session.update(stroke_limit=round(value)),
        )
        self._dither = self._checkbox("Dithering (more strokes)", "dither")
        self._opacity = LabeledSlider(
            "Image opacity", 15, 90, 5, "%",
            lambda value: session.update(overlay_opacity=round(value) / 100),
        )
        self._lock = self._checkbox("Keep proportions", "lock_aspect")
        self._outline = self._checkbox("Outline while painting", "show_outline")

        self._presets = ft.SegmentedButton(
            segments=[ft.Segment(value=name, label=name) for name in TIMING_PRESETS],
            selected=["Normal"], allow_empty_selection=True, show_selected_icon=False,
            on_change=self._choose_preset,
        )
        self._delays = {
            name: LabeledSlider(*options, on_commit=self._delay_setter(name))
            for name, options in _DELAYS.items()
        }

        self._view = ft.SegmentedButton(
            segments=[
                ft.Segment(value="plan", label="32 colors"),
                ft.Segment(value="original", label="Original"),
            ],
            selected=["plan"], show_selected_icon=False, on_change=lambda event: self._show(),
        )
        self._preview = ft.Container(
            expand=True, alignment=ft.Alignment.CENTER, bgcolor=CARD,
            border=ft.Border.all(1, BORDER), border_radius=8, padding=8,
        )
        self._stats = ft.Text(size=13, color=TEXT)
        self._dry_run = ft.Switch(
            label="Dry run, no clicks", active_color=ACCENT,
            on_change=lambda event: session.update(dry_run=event.control.value),
        )
        self._overlay_button = ft.OutlinedButton(
            "Place", icon=ft.Icons.OPEN_IN_FULL, on_click=self._open_overlay
        )
        self._start_button = ft.Button(
            "Start", icon=ft.Icons.PLAY_ARROW, bgcolor=ACCENT, color=BACKGROUND,
            on_click=self._start,
        )
        self._restart_button = ft.TextButton(
            "From first stroke", on_click=lambda event: session.restart()
        )
        self._cancel_button = ft.OutlinedButton(
            "Stop (F10)", icon=ft.Icons.STOP, on_click=lambda event: session.cancel()
        )
        self._bar = ft.ProgressBar(value=0, color=ACCENT, bgcolor=BORDER)
        self._status = ft.Text(
            "Choose an image and complete calibration", size=16, color=TEXT, expand=True
        )

    def _layout(self) -> ft.Control:
        self._settings = ft.Column(
            [
                card(
                    "Image",
                    ft.Button(
                        "Choose PNG, JPG, WebP", icon=ft.Icons.IMAGE_OUTLINED,
                        on_click=self._pick,
                    ),
                ),
                card(
                    "Calibration",
                    ft.Row(
                        [self._palette_button, self._slider_button], wrap=True, spacing=8,
                    ),
                    note(
                        "Editor panels the program clicks automatically. Manually set "
                        "\"Spacing\" to 0.01 and \"Opacity\" to 1.00"
                    ),
                    note(
                        "\"Size\" is selected automatically: up to 6 test strokes are made "
                        "inside the image before painting, then painted over"
                    ),
                ),
                card(
                    "Processing", self._background.control,
                    note(
                        "Background spots or lines remain: increase. Light details disappear: "
                        "decrease. 0: leave the background unchanged"
                    ),
                    self._overlap.control,
                    note("Skin visible between strokes: increase. Painting too slow: decrease"),
                    self._threshold.control, self._dither, self._limit.control,
                ),
                card(
                    "Placement",
                    note(
                        "Frame handles: resize. Inside the frame: move; outside: "
                        "rotate. Arrow keys: precise resizing; Shift + arrows: move. "
                        "Enter: confirm; Esc: cancel"
                    ),
                    self._opacity.control, self._lock, self._outline,
                ),
                card(
                    "Delays", self._presets,
                    ft.ExpansionTile(
                        title=note("Adjust manually"),
                        controls=[slider.control for slider in self._delays.values()],
                    ),
                ),
            ],
            width=340, spacing=10, scroll=ft.ScrollMode.AUTO,
        )
        work = ft.Column(
            [
                ft.Row([self._view]),
                self._preview,
                self._stats,
                self._dry_run,
                ft.Row(
                    [
                        self._overlay_button, self._start_button, self._cancel_button,
                        self._restart_button,
                    ],
                    wrap=True, spacing=8,
                ),
                self._bar,
            ],
            expand=True, spacing=10,
        )
        return ft.Column(
            [
                ft.Row(
                    [self._settings, work], expand=True, spacing=12,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                ft.Row([self._status]),
            ],
            expand=True, spacing=10,
        )

    @staticmethod
    def _button(text: str, command: Callable[[], bool]) -> ft.OutlinedButton:
        return ft.OutlinedButton(text, on_click=lambda event: command())

    def _checkbox(self, text: str, setting: str) -> ft.Checkbox:
        return ft.Checkbox(
            label=text, active_color=ACCENT,
            on_change=lambda event: self._session.update(**{setting: event.control.value}),
        )

    # --- User commands ---

    async def _pick(self, event: ft.ControlEvent) -> None:
        files = await self._picker.pick_files(
            dialog_title="Tattoo image",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=["png", "jpg", "jpeg", "webp"],
        )
        if files and files[0].path:
            # Large files take time to open; keep the window responsive.
            await asyncio.to_thread(self._session.load, files[0].path)

    async def _open_overlay(self, event: ft.ControlEvent) -> None:
        if self._session.image is None:
            self._session.open_overlay()  # report that an image is required
        else:
            await self._minimize_and(self._session.open_overlay)

    async def _start(self, event: ft.ControlEvent) -> None:
        await self._minimize_and(self._session.start_painting)

    async def _minimize_and(self, command: Callable[[], bool]) -> None:
        """Move this window off the canvas; _show restores it when the task ends."""
        window = self._page.window
        window.minimized = True
        self._page.update()
        await asyncio.sleep(_MINIMIZE_S)
        if command():
            self._minimized = True
        else:
            window.minimized = False
            self._page.update()

    def _choose_preset(self, event: ft.ControlEvent) -> None:
        if event.control.selected:
            self._session.update(timings=TIMING_PRESETS[event.control.selected[0]])
        else:
            self._show()  # clicking again must not clear the selection

    def _delay_setter(self, name: str) -> Callable[[float], None]:
        def apply(value: float) -> None:
            timings = replace(self._session.config.timings, **{name: round(value)})
            self._session.update(timings=timings)

        return apply

    # --- Display ---

    def _show(self) -> None:
        session, config = self._session, self._session.config
        busy = session.job is not None
        self._show_window(session.job)

        for button, job, ready in (
            (self._palette_button, "calibration \"Color\"",
             config.palette_first and config.palette_last),
            (self._slider_button, "calibration \"Size\"",
             config.slider_start and config.slider_end),
        ):
            # An arrow replaces the checkmark while waiting for user input.
            if session.job == job:
                button.icon = ft.Icons.ARROW_FORWARD
            else:
                button.icon = ft.Icons.CHECK if ready else None

        self._overlap.show(config.overlap * 100)
        self._background.show(config.background_tolerance)
        self._threshold.show(config.white_threshold)
        self._limit.show(config.stroke_limit)
        self._opacity.show(config.overlay_opacity * 100)
        self._dither.value = config.dither
        self._lock.value = config.lock_aspect
        self._outline.value = config.show_outline
        self._dry_run.value = config.dry_run
        self._presets.selected = [
            name for name, timings in TIMING_PRESETS.items() if timings == config.timings
        ]
        for name, slider in self._delays.items():
            slider.show(getattr(config.timings, name))

        self._settings.disabled = self._dry_run.disabled = busy
        self._overlay_button.disabled = busy or session.image is None
        blocked = busy or not session.plan or not session.placed
        self._start_button.disabled = blocked
        # Flet does not dim a custom button color automatically.
        self._start_button.bgcolor = BORDER if blocked else ACCENT
        self._start_button.color = MUTED if blocked else BACKGROUND
        self._start_button.content = "Resume" if session.done else "Start"
        self._restart_button.visible = bool(session.done) and not busy
        self._cancel_button.disabled = not busy
        self._show_preview()
        self._show_stats()

    def _show_window(self, job: str | None) -> None:
        window = self._page.window
        # Keep calibration instructions visible above the game.
        window.always_on_top = bool(job) and job.startswith("calibration")
        if job is None and self._minimized:
            self._minimized = False
            window.minimized = False

    def _show_preview(self) -> None:
        original = self._view.selected == ["original"]
        png = self._session.original_png if original else self._session.plan_png
        if png:
            self._preview.content = ft.Image(
                src=png, fit=ft.BoxFit.CONTAIN, gapless_playback=True
            )
        else:
            self._preview.content = note("The preview will appear here")

    def _show_stats(self) -> None:
        plan, config = self._session.plan, self._session.config
        self._stats.color = TEXT
        if self._session.image is None:
            self._stats.value = "No image selected"
        elif plan is None:
            self._stats.value = "Calculating strokes…"
        else:
            minutes = plan.estimate_seconds(config.timings) / 60
            self._stats.value = (
                f"Strokes: {len(plan.strokes)}, colors: {plan.color_count}, "
                f"brush sizes: {plan.size_count}, about {minutes:.1f} min"
            )
            if not config.brushes:
                self._stats.value += ". The estimate improves after measuring the brush in-game"
            if plan.exceeds(config.stroke_limit):
                self._stats.color = WARNING
                self._stats.value += (
                    f". Over {config.stroke_limit}: the server may not save the tattoo"
                )
            if self._session.brush_is_coarse:
                self._stats.color = WARNING
                self._stats.value += (
                    ". The image is too small even for the thinnest brush; details will merge: "
                    "enlarge the image or move the camera closer"
                )
            if self._session.background_left:
                self._stats.value += ". Background unchanged: already transparent or not a solid color"
            if not self._session.placed:
                self._stats.value += ". Place the image to start"

    def _show_status(self, text: str, error: bool) -> None:
        self._status.value = text
        self._status.color = ERROR if error else TEXT

    def _show_progress(self, progress: Progress) -> None:
        self._bar.value = progress.done / progress.total if progress.total else 0
        text = f"{progress.state.value}: {progress.done}/{progress.total}"
        if progress.message:
            text += f". {progress.message}"
        self._show_status(text, progress.state == State.STOPPED)
