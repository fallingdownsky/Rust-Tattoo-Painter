"""Run the program: python -m src.main

With --trainer, use the trainer window (python -m tools.trainer) instead of the game.
"""

from __future__ import annotations

import argparse

import flet as ft

from src.config import DEFAULT_PATH, TRAINER_PATH, TRAINER_TITLE, ConfigError, load_config
from src.core.win32_input import Win32Screen, enable_dpi_awareness
from src.session import Session
from src.ui.app import App


def main() -> None:
    parser = argparse.ArgumentParser(description="Automatic tattoo painter for Rust")
    parser.add_argument("--trainer", action="store_true", help="use the trainer window")
    args = parser.parse_args()
    path = TRAINER_PATH if args.trainer else DEFAULT_PATH
    try:
        enable_dpi_awareness()
        config = load_config(path)
        screen = Win32Screen()
    except (ConfigError, OSError) as error:
        raise SystemExit(f"Error: {error}") from error
    if args.trainer:
        config.window_title = TRAINER_TITLE

    session = Session(config, path, screen)

    def start(page: ft.Page) -> None:
        App(page, session)

    try:
        ft.run(start)
    finally:
        session.close()


if __name__ == "__main__":
    main()
