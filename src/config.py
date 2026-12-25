"""Settings and calibration, stored in config.json beside the program."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from src.core.palette import DEFAULT_COLORS, RGB
from src.core.paths import Brush
from src.core.planner import DEFAULT_STROKE_LIMIT, Rect, Timings

BASE_DIR = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path()
DEFAULT_PATH = BASE_DIR / "config.json"
TRAINER_PATH = BASE_DIR / "config.trainer.json"
TRAINER_TITLE = "Rust Tattoo Trainer"
Point = tuple[int, int]


class ConfigError(ValueError):
    """Invalid settings file; the message is safe to show to the user."""


@dataclass(slots=True)
class Config:
    # Exact title of the window where painting is allowed.
    window_title: str = "Rust"

    # Calibration in screen pixels. None means not yet calibrated.
    palette_first: Point | None = None
    palette_last: Point | None = None
    palette_colors: list[RGB] = field(default_factory=lambda: list(DEFAULT_COLORS))
    # Last image location: the overlay starts here. Confirmed with Enter.
    canvas: Rect | None = None
    slider_start: Point | None = None
    slider_end: Point | None = None
    # Measured before the last painting, smallest first. Used by the preview.
    brushes: list[Brush] = field(default_factory=list)

    timings: Timings = field(default_factory=Timings)
    overlap: float = 0.2  # fraction of the brush width shared by adjacent rows
    # Background variation to remove: 0–255 per channel; 0 leaves it unchanged.
    background_tolerance: int = 25
    white_threshold: int = 240
    stroke_limit: int = DEFAULT_STROKE_LIMIT
    dither: bool = False

    # Dry run: move the mouse along strokes without clicking.
    dry_run: bool = True
    overlay_opacity: float = 0.55
    lock_aspect: bool = True
    show_outline: bool = False

    def missing(self) -> list[str]:
        """Return the calibration steps required before painting."""
        checks = {
            "\"Color\"": self.palette_first and self.palette_last,
            "\"Size\"": self.slider_start and self.slider_end,
        }
        return [name for name, done in checks.items() if not done]


def load_config(path: Path = DEFAULT_PATH) -> Config:
    """Load settings, or return defaults if the file does not exist."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Config()
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path} is corrupted: {error}. Delete it and recalibrate") from error
    try:
        return _from_dict(raw)
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        raise ConfigError(f"Invalid value in {path}: {error}") from error


def save_config(config: Config, path: Path = DEFAULT_PATH) -> None:
    """Write through a temporary file to protect the previous calibration on failure."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _from_dict(raw: dict) -> Config:
    # Ignore unknown keys: the file may be from another version.
    known = {f.name for f in fields(Config)}
    data = {key: value for key, value in raw.items() if key in known}
    for key in ("palette_first", "palette_last", "slider_start", "slider_end"):
        if data.get(key) is not None:
            x, y = data[key]
            data[key] = (int(x), int(y))
    if data.get("canvas") is not None:
        data["canvas"] = Rect(**data["canvas"])
    if "brushes" in data:
        data["brushes"] = [Brush(**brush) for brush in data["brushes"]]
    if "timings" in data:
        data["timings"] = Timings(**data["timings"])
        if min(asdict(data["timings"]).values()) < 0 or data["timings"].speed_px_s <= 0:
            raise ValueError("delays cannot be negative; speed must be greater than 0")
    if "palette_colors" in data:
        data["palette_colors"] = [(int(r), int(g), int(b)) for r, g, b in data["palette_colors"]]
        if len(data["palette_colors"]) != len(DEFAULT_COLORS):
            raise ValueError(f"the palette must contain {len(DEFAULT_COLORS)} colors")
    config = Config(**data)
    if not 0.2 <= config.overlap <= 0.8:
        raise ValueError("overlap must be between 0.2 and 0.8")
    if not 0 <= config.background_tolerance <= 255:
        raise ValueError("background_tolerance must be between 0 and 255")
    if not 0.15 <= config.overlay_opacity <= 0.9:
        raise ValueError("overlay_opacity must be between 0.15 and 0.9")
    return config
