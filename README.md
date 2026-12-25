# Rust Tattoo Painter

An automatic tattoo painter for Rust (the Skin Deep update). It converts an image to the game's 32 colors and draws it with the mouse directly in the tattoo editor, tracing outlines and filling shapes.

## Screenshots

| Placing the image | Painted in the editor |
| --- | --- |
| ![Image overlay placed on the character's back](docs/overlay.png) | ![The back tattoo after painting](docs/result.png) |

| Chest | Back | Arm |
| --- | --- | --- |
| ![Chest tattoo in game](docs/ingame-front.png) | ![Back tattoo in game](docs/ingame-back.png) | ![Arm tattoo in the editor](docs/sleeve.png) |

![Application window with the 32-color preview](docs/app.png)

## Read before installing

- **Facepunch's rules prohibit software that automates gameplay.** Using this tool may result in a ban. Use it at your own risk.
- **A saved tattoo cannot be erased.** The program never saves it for you: you must click SAVE AND EXIT yourself.
- This project is not affiliated with or endorsed by Facepunch Studios.

## Features

- Opens PNG, JPG, and WebP images and previews them in 32 colors.
- Removes a solid-color background of any color, including shadows, gradients, and compression noise.
- Places the image directly over the game: move, resize, and rotate it with the mouse, as in an image editor.
- Automatically measures the brush and chooses sizes: large brushes for fills, small ones for edges and details.
- Moves the mouse smoothly: neighboring lines join into a single stroke, and the next stroke starts nearby.
- Checks that the game selected the right color and retries missed clicks.

## Requirements

- Windows 10 or 11.
- Python 3.11 or later ([python.org](https://www.python.org/downloads/)). Select **Add python.exe to PATH** during installation.
- Rust running in **Borderless** or **Windowed** mode, without administrator privileges.
- Internet access on the first launch: Flet downloads its desktop window from GitHub.

Tested on Python 3.14 at 1920×1080. Other resolutions have not been tested.

## Installation

Download the project (**Code → Download ZIP** on GitHub, then extract it) or clone it with git. Open PowerShell in the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch:

```powershell
.\.venv\Scripts\python.exe -m src.main
```

## Usage

1. **Prepare the editor.** Select the Brush, set **Spacing** to 0.01 and **Opacity** to 1.00. Do not move the camera afterward.
2. **Calibrate** (once). Click **Color** in the program, then click the center of the top-left color in the game, followed by the bottom-right color. Click **Size**, then click the start and end of the slider. Repeat only if the game window moves or the resolution changes.
3. **Choose an image.**
4. **Click Place**, position the image on clean skin, and press Enter. The program will draw only within that area.
5. **Do a dry run** (enabled by default): click **Start** to move the mouse along the strokes without clicking.
6. **Draw.** Turn off the dry run and click **Start** again. The program first draws up to 6 test strokes inside the image to measure the brush, then paints over them as it draws the image. Do not touch the mouse.
7. **Check the result**, then click SAVE AND EXIT yourself.

If you move or zoom the camera, place the image again: the program will measure the brush again.

## Controls

The mouse is busy while drawing, so two hotkeys are available:

| Key | Action |
| --- | --- |
| F8 | Pause / Resume |
| F10 | Stop or cancel |

While the program is open, other programs do not receive these keys. Drawing also stops if you move the mouse, the game window loses focus, or the cursor reaches the top-left corner of the screen. The **Resume** button continues from the same stroke.

While placing the image:

| Control | Action |
| --- | --- |
| Drag inside the frame | Move |
| Drag a corner | Resize; Shift reverses the keep-proportions setting |
| Drag the middle of a side | Change only the width or height |
| Alt while resizing | Resize from the center |
| Drag outside the frame or drag the round handle | Rotate; hold Shift for 15° steps |
| Arrow keys | Right and up enlarge; left and down shrink |
| Shift + arrow keys | Move by 1 pixel |
| Mouse wheel | Resize |
| Shift / Ctrl + mouse wheel | Change width / height when Keep proportions is off |
| Q / E or Alt + mouse wheel | Rotate; Shift + Q / E uses 15° steps |
| [ and ] | Change image opacity (the two keys to the right of P, in any keyboard layout) |
| Tab | Switch between Original and 32 colors |
| Enter / Esc | Save placement / cancel |

If the keys do not respond, click the image once.

## Settings

| Setting | What it does |
| --- | --- |
| Background removal | Controls how much background variation to remove; 0 leaves the background unchanged |
| Row overlap | Controls how much neighboring strokes overlap |
| White threshold | Determines which pixels count as white and are skipped |
| Dithering (more strokes) | Mixes colors using dots; greatly increases the stroke count |
| Warn if stroke count exceeds | Warns when a tattoo may be too complex for the server to save |
| Image opacity | Controls image transparency during placement |
| Keep proportions | Prevents distorting the image |
| Outline while painting | Shows a click-through frame |
| Delays | Fast, Normal, Slow, or manual settings |

Settings and calibration are stored in `config.json` in the project folder.

## Troubleshooting

- **Background spots or lines remain.** Increase **Background removal**. If pale details disappear, decrease it. The program cannot remove a busy photographic background; use an image with a transparent background.
- **Details merge together.** Details thinner than the smallest brush cannot be drawn. Move the camera closer or enlarge the image.
- **Skin shows between strokes.** Increase **Row overlap**.
- **Corners are cut off.** Increase **Pause at line corners** under Delays.
- **"The test stroke did not appear".** Make sure the Brush is selected and Opacity is 1.00.
- **"The game is not selecting the color".** Repeat Color calibration.
- **"Windows blocked mouse movement".** Run the game without administrator privileges.
- **F8 or F10 is already in use.** Close the program using that key, then restart this program.
- **The program does not draw near the edge.** It avoids the area to the right of the Color panel and the top 12% of the game window, where the game's buttons are located.

## How it works

The program only captures the screen and moves the mouse through Win32 SendInput. It does not read game memory, open the game's process, inject anything, or communicate with the game over the network. It clicks only in three places: the image placement area, the 32 colors, and the Size slider.

## Development

### Trainer

A window resembling the editor lets you check the program without the game. Run these commands in two terminals:

```powershell
.\.venv\Scripts\python.exe -m tools.trainer
.\.venv\Scripts\python.exe -m src.main --trainer
```

Trainer calibration is stored separately in `config.trainer.json`.

### Command line

```powershell
.\.venv\Scripts\python.exe -m tools.simulate cat.png
.\.venv\Scripts\python.exe -m tools.paint --help
```

`simulate` saves a preview to `simulation.png` without the game. `paint` calibrates and draws from the console, with its own hotkeys: F6 and F9.

### Structure

- `src/core/`: background removal, palette, stroke planning and ordering, brush measurement, calibration, mouse input, hotkeys, and drawing
- `src/overlay/`: image placement window over the game
- `src/session.py`: connects the components, independent of the UI
- `src/ui/`: Flet interface
- `tools/`: trainer, console entry point, and PNG simulation
- `tests/`: tests

### Tests

```powershell
.\.venv\Scripts\python.exe -m compileall -q src tests tools
.\.venv\Scripts\python.exe -m pytest
```

Tests do not interact with the mouse or windows: check Windows-specific behavior in the trainer.

## License

MIT. See [LICENSE](LICENSE).

## Credits

Built with Claude Opus 5.6 and Sonnet 5.6.
