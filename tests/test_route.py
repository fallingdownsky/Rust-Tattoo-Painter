"""Stroke ordering: the mouse should not jump across the image."""

import math
import random
import unittest

from src.core.route import shortest_route


def travel(lines, route):
    """Mouse travel between lines with the button released."""
    placed = [lines[number][::-1] if back else lines[number] for number, back in route]
    return sum(math.dist(a[-1], b[0]) for a, b in zip(placed, placed[1:]))


class RouteTest(unittest.TestCase):
    def test_neighbours_follow_each_other(self):
        lines = [[(x, 0), (x + 5, 0)] for x in (40, 0, 30, 10, 20)]
        route = shortest_route(lines, (0, 0))
        self.assertEqual(route, [(1, False), (3, False), (4, False), (2, False), (0, False)])

    def test_rows_go_back_and_forth(self):
        lines = [[(0, y), (50, y)] for y in range(0, 20, 5)]
        route = shortest_route(lines, (0, 0))
        self.assertEqual(route, [(0, False), (1, True), (2, False), (3, True)])

    def test_every_line_is_drawn_once_and_path_is_short(self):
        rng = random.Random(3)
        lines = []
        for _ in range(200):
            x, y = rng.randrange(400), rng.randrange(400)
            lines.append([(x, y), (x + rng.randrange(-8, 9), y + rng.randrange(-8, 9))])
        route = shortest_route(lines, (0, 0))
        self.assertEqual(sorted(number for number, _ in route), list(range(200)))
        given = travel(lines, [(number, False) for number in range(200)])
        self.assertLess(travel(lines, route), given / 5)

    def test_no_lines(self):
        self.assertEqual(shortest_route([], (0, 0)), [])

    def test_dots(self):
        lines = [[(30, 0)], [(10, 0)], [(20, 0)]]
        numbers = [number for number, _ in shortest_route(lines, (0, 0))]
        self.assertEqual(numbers, [1, 2, 0])


if __name__ == "__main__":
    unittest.main()
