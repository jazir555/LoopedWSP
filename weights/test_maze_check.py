"""Checks of the maze checker. Run with python test_maze_check.py."""
import unittest

import run


class TestMazeCheck(unittest.TestCase):
    def test_no_path(self):
        walled = "####" "#S##" "##G#" "####"
        self.assertEqual(run.maze_check(walled, walled, 4), (False, False, False))
        solved = "####" "#So#" "##G#" "####"
        self.assertEqual(run.maze_check(solved.replace("o", " "), solved, 4), (True, True, True))


if __name__ == "__main__":
    unittest.main()
