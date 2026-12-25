"""Trainer: a window resembling the tattoo editor for checking the program without the game.

python -m tools.trainer
"""

from __future__ import annotations

import sys
import tkinter as tk

from src.config import TRAINER_TITLE
from src.core.palette import COLUMNS, DEFAULT_COLORS, ROWS
from src.core.planner import SKIN

CANVAS_SIZE = 600
CELL = 44
MIN_BRUSH, MAX_BRUSH = 2, 40


def to_hex(color: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % color


class Trainer:
    def __init__(self, root: tk.Tk) -> None:
        self.brush = 12.0
        self.color = DEFAULT_COLORS[0]
        self.selected = 0
        self.strokes = 0
        self.mistakes = 0
        self.last: tuple[int, int] | None = None

        root.title(TRAINER_TITLE)
        root.configure(bg="#1a1c23")
        root.resizable(False, False)
        self.canvas = tk.Canvas(
            root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg=to_hex(SKIN), highlightthickness=0
        )
        self.canvas.grid(row=0, column=0, rowspan=4, padx=16, pady=16)
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        self._label(root, "Size").grid(row=0, column=1, sticky="sw", padx=16)
        self.slider = tk.Canvas(
            root, width=COLUMNS * CELL, height=24, bg="#3a3d46", highlightthickness=0
        )
        self.slider.grid(row=1, column=1, padx=16, sticky="n")
        self.slider.bind("<Button-1>", self.resize)
        self.slider.bind("<B1-Motion>", self.resize)

        self.palette = tk.Canvas(
            root, width=COLUMNS * CELL, height=ROWS * CELL, bg="#1a1c23", highlightthickness=0
        )
        self.palette.grid(row=2, column=1, padx=16)
        for index, color in enumerate(DEFAULT_COLORS):
            x, y = index % COLUMNS * CELL, index // COLUMNS * CELL
            self.palette.create_rectangle(
                x + 3, y + 3, x + CELL - 3, y + CELL - 3, fill=to_hex(color)
            )
        self.palette.bind("<Button-1>", self.pick)

        # The program must never click this button.
        save = tk.Label(root, text="SAVE AND EXIT", bg="#5a7a2a", fg="white", pady=10)
        save.grid(row=3, column=1, sticky="ew", padx=16)
        save.bind("<Button-1>", self.save)

        self.status = self._label(root, "")
        self.status.grid(row=4, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 12))
        self.show()

    @staticmethod
    def _label(root: tk.Tk, text: str) -> tk.Label:
        return tk.Label(root, text=text, bg="#1a1c23", fg="white", font=("Segoe UI", 11))

    def press(self, event: tk.Event) -> None:
        self.last = (event.x, event.y)
        self.dab(event.x, event.y)
        self.strokes += 1
        self.show()

    def drag(self, event: tk.Event) -> None:
        if self.last:
            self.canvas.create_line(
                *self.last, event.x, event.y,
                width=self.brush, fill=to_hex(self.color), capstyle=tk.ROUND,
            )
            self.last = (event.x, event.y)

    def release(self, event: tk.Event) -> None:
        self.last = None

    def dab(self, x: int, y: int) -> None:
        r = self.brush / 2
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=to_hex(self.color), width=0)

    def resize(self, event: tk.Event) -> None:
        share = min(1.0, max(0.0, event.x / (COLUMNS * CELL - 1)))
        self.brush = MIN_BRUSH + share * (MAX_BRUSH - MIN_BRUSH)
        self.show()

    def pick(self, event: tk.Event) -> None:
        index = event.y // CELL * COLUMNS + event.x // CELL
        self.selected = min(index, len(DEFAULT_COLORS) - 1)
        self.color = DEFAULT_COLORS[self.selected]
        self.show()

    def save(self, event: tk.Event) -> None:
        self.mistakes += 1
        self.show()

    def show(self) -> None:
        x = (self.brush - MIN_BRUSH) / (MAX_BRUSH - MIN_BRUSH) * COLUMNS * CELL
        self.slider.delete("all")
        self.slider.create_rectangle(0, 0, x, 24, fill="#6f7685", width=0)
        # White selection frame, as in the game: the program uses it to verify clicks.
        x, y = self.selected % COLUMNS * CELL, self.selected // COLUMNS * CELL
        self.palette.delete("frame")
        self.palette.create_rectangle(
            x + 1, y + 1, x + CELL - 2, y + CELL - 2, outline="white", width=2, tags="frame"
        )
        self.status.config(
            text=f"Brush: {self.brush:.0f} px   Color: {self.color}   Strokes: {self.strokes}   "
            f"SAVE clicks: {self.mistakes}",
            fg="#ff5555" if self.mistakes else "white",
        )


def main() -> None:
    if sys.platform == "win32":
        from src.core.win32_input import enable_dpi_awareness

        enable_dpi_awareness()
    root = tk.Tk()
    Trainer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
