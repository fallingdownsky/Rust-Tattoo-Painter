"""Painting tests with a fake screen and clock: no real mouse movement."""

import math
from itertools import pairwise

import pytest

from src.core.calibration import Layout, palette_cells
from src.core.painter import Painter, State
from src.core.paths import Brush
from src.core.planner import Plan, Rect, Stroke, Timings

CANVAS = Rect(100, 100, 400, 400)
SMALL, LARGE = (520, 50), (560, 50)  # Size slider points
BRUSHES = (Brush.hard(8), Brush.hard(20, 0.5))
LAYOUT = Layout(CANVAS, tuple(palette_cells((500, 100), (590, 310))), (SMALL, LARGE))
GAME, OTHER = 7, 8
STROKES = (
    Stroke(5, ((150, 200), (350, 200))), Stroke(5, ((150, 210), (250, 210))),
    Stroke(0, ((300, 220),)),
)


class FakeScreen:
    """Record actions; call hook on each clock step."""

    def __init__(self):
        self.now = 0.0
        self.cursor = (900, 900)
        self.window = GAME
        self.title = "Rust"
        self.held = False
        self.can_focus = True
        self.blocked = False
        self.log = []
        self.hook = lambda: None

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.hook()

    def move_to(self, x, y):
        self.log.append(("drag" if self.held else "move", (x, y)))
        if not self.blocked:
            self.cursor = (x, y)

    def button_down(self):
        assert not self.held
        self.held = True
        self.log.append(("down", self.cursor))

    def button_up(self):
        if self.held:
            self.log.append(("up", self.cursor))
        self.held = False

    def position(self):
        return self.cursor

    def foreground(self):
        return self.window, self.title

    def focus(self, window):
        self.log.append(("focus", window))
        if self.can_focus:
            self.window = window
        return self.can_focus

    def points(self, kind):
        return [point for name, point in self.log if name == kind]


def make(screen, strokes=STROKES, timings=Timings(), **options):
    options.setdefault("dry_run", False)
    return Painter(
        screen, LAYOUT, Plan(tuple(strokes), CANVAS, BRUSHES), timings, "Rust",
        clock=screen.clock, sleep=screen.sleep, **options,
    )


def once_when(condition, action):
    """Perform an action once when the condition becomes true."""
    fired = []

    def hook():
        if not fired and condition():
            fired.append(True)
            action()
    return hook


def test_draws_everything_in_order():
    screen = FakeScreen()
    result = make(screen).run()
    assert (result.state, result.done) == (State.DONE, 3)
    assert screen.points("down") == [
        SMALL, LAYOUT.cells[5], (150, 200), (150, 210), LAYOUT.cells[0], (300, 220),
    ]
    assert screen.points("up") == [
        SMALL, LAYOUT.cells[5], (350, 200), (250, 210), LAYOUT.cells[0], (301, 220),
    ]
    assert not screen.held


def test_brush_size_changes_only_when_needed():
    screen = FakeScreen()
    line = ((150, 200), (350, 200))
    strokes = [Stroke(5, line, 1), Stroke(5, line, 1), Stroke(5, line, 0)]
    assert make(screen, strokes).run().state == State.DONE
    assert screen.points("down") == [LARGE, LAYOUT.cells[5], line[0], line[0], SMALL, line[0]]


def test_missed_color_click_is_repeated():
    screen = FakeScreen()
    answers = iter([1, 5, None])
    painter = make(screen, selected_color=lambda: next(answers))
    assert painter.run().state == State.DONE
    assert screen.points("down")[:4] == [SMALL, LAYOUT.cells[5], LAYOUT.cells[5], (150, 200)]


def test_never_paints_with_wrong_color():
    screen = FakeScreen()
    result = make(screen, selected_color=lambda: 1).run()
    assert result.state == State.STOPPED and "not selecting the color" in result.message
    assert not any(LAYOUT.zone_at(*point) == "canvas" for point in screen.points("down"))


def test_cursor_is_parked_away_from_canvas():
    screen = FakeScreen()
    assert make(screen, STROKES[:1], park=True).run().state == State.DONE
    assert screen.cursor == SMALL
    assert not screen.held and len(screen.points("down")) == 3


def test_mouse_is_dragged_in_small_steps():
    screen = FakeScreen()
    make(screen, STROKES[:1]).run()
    xs = [150] + [x for x, _ in screen.points("drag")]
    assert xs[-1] == 350
    assert max(b - a for a, b in zip(xs, xs[1:])) <= 7


def test_mouse_glides_to_next_stroke():
    screen = FakeScreen()
    make(screen, STROKES[:2]).run()
    first_up = screen.log.index(("up", (350, 200)))
    path = [(350, 200)] + [point for name, point in screen.log[first_up:] if name == "move"]
    assert path[-1] == (150, 210)
    assert max(math.dist(a, b) for a, b in pairwise(path)) < 30


def test_broken_line_is_drawn_without_lifting_and_waits_at_corners():
    screen = FakeScreen()
    corner_times = []
    screen.hook = lambda: screen.cursor == (250, 200) and corner_times.append(screen.now)
    stroke = Stroke(5, ((150, 200), (250, 200), (250, 260), (150, 200)))
    painter = make(screen, [stroke], countdown_s=0)
    assert painter.run().state == State.DONE
    assert screen.points("down")[2:] == [(150, 200)]
    drag = screen.points("drag")
    assert drag.index((250, 200)) < drag.index((250, 260)) < len(drag) - 1
    assert drag[-1] == (150, 200)
    # Longer than one frame at 60 FPS.
    assert max(corner_times) - min(corner_times) > 0.017


def test_dry_run_moves_but_never_presses():
    screen = FakeScreen()
    assert make(screen, dry_run=True).run().state == State.DONE
    assert screen.points("move")
    assert not screen.points("down") and not screen.points("up")


@pytest.mark.parametrize("timings", [Timings(), Timings(80, 120, 20, 20, 30, 1400)])
def test_real_duration_matches_estimate(timings):
    screen = FakeScreen()
    painter = make(screen, STROKES * 5, timings, countdown_s=0)
    painter.run()
    expected = Plan(STROKES * 5, CANVAS, BRUSHES).estimate_seconds(timings)
    assert screen.now == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize(("change", "message"), [
    (lambda s: setattr(s, "cursor", (s.cursor[0], s.cursor[1] + 15)), "manually"),
    (lambda s: setattr(s, "cursor", (0, 0)), "corner"),
    (lambda s: setattr(s, "window", OTHER), "focus"),
])
def test_interference_stops_and_releases_button(change, message):
    screen = FakeScreen()
    screen.hook = once_when(lambda: screen.held and screen.cursor[0] == 350, lambda: change(screen))
    result = make(screen).run()
    assert result.state == State.STOPPED
    assert message in result.message
    assert result.done == 0
    assert not screen.held
    assert len(screen.points("down")) == 3  # slider, color, first stroke, and nothing else


def test_f10_stops_during_stroke_and_countdown():
    for condition in (lambda s: s.held, lambda s: s.now > 1):
        screen = FakeScreen()
        painter = make(screen)
        screen.hook = once_when(lambda: condition(screen), painter.stop)
        result = painter.run()
        assert result.state == State.STOPPED and "F10" in result.message
        assert not screen.held


def test_pause_returns_focus_and_repeats_interrupted_stroke():
    screen = FakeScreen()
    painter = make(screen)

    def pause():
        painter.toggle_pause()
        paused_at = screen.now

        def user_works_elsewhere():
            assert not screen.held or screen.now - paused_at < 0.05
            screen.cursor, screen.window = (700, 20), OTHER
            if screen.now > paused_at + 5:
                screen.hook = lambda: None
                painter.toggle_pause()
        screen.hook = once_when(lambda: not screen.held, lambda: setattr(
            screen, "hook", user_works_elsewhere))

    screen.hook = once_when(lambda: screen.held and 180 < screen.cursor[0] < 340
                            and screen.cursor[1] == 200, pause)
    assert painter.run().state == State.DONE
    after = screen.log[screen.log.index(("focus", GAME)):]
    downs = [point for name, point in after if name == "down"]
    assert downs[:3] == [SMALL, LAYOUT.cells[5], (150, 200)]
    assert downs[-1] == (300, 220)


def test_stays_paused_when_focus_is_refused():
    screen = FakeScreen()
    reports = []
    painter = make(screen, on_progress=reports.append)
    screen.can_focus = False

    def pause():
        painter.toggle_pause()
        screen.hook = once_when(lambda: not screen.held, painter.toggle_pause)
    screen.hook = once_when(lambda: screen.held, pause)
    # Do not press F8 again, so F10 ends the run.
    limit = 60
    original = screen.sleep

    def sleep(seconds):
        original(seconds)
        if screen.now > limit:
            painter.stop()
    painter._sleep = sleep
    assert painter.run().state == State.STOPPED
    assert any("Could not return" in r.message for r in reports)
    assert not screen.held


def test_continues_from_given_stroke():
    screen = FakeScreen()
    assert make(screen).run(start=2).state == State.DONE
    assert screen.points("down") == [SMALL, LAYOUT.cells[0], (300, 220)]


def test_wrong_window_is_never_touched():
    screen = FakeScreen()
    screen.title = "Rust - Google Chrome"
    result = make(screen).run()
    assert result.state == State.STOPPED and "Chrome" in result.message
    assert screen.log == []


@pytest.mark.parametrize("stroke", [
    Stroke(0, ((150, 50), (200, 50))), Stroke(0, ((380, 200), (430, 200))),
    Stroke(0, ((150, 200), (150, 300), (150, 90))),
])
def test_never_presses_outside_allowed_zones(stroke):
    screen = FakeScreen()
    result = make(screen, [stroke]).run()
    assert result.state == State.STOPPED and "zone" in result.message
    allowed = {SMALL, LAYOUT.cells[0]}
    for name, point in screen.log:
        if name in ("down", "drag", "up"):
            assert point in allowed or LAYOUT.zone_at(*point) == "canvas"
    assert not screen.held


def test_blocked_mouse_is_reported_before_any_press():
    screen = FakeScreen()
    screen.blocked = True
    result = make(screen).run()
    assert "administrator" in result.message
    assert screen.points("down") == []


def test_button_is_released_when_windows_fails():
    screen = FakeScreen()

    def fail():
        raise OSError("SendInput")
    screen.hook = once_when(lambda: screen.held, fail)
    assert make(screen).run().state == State.STOPPED
    assert not screen.held
