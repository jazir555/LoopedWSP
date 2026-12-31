"""Checks of the runner's loop count. Run with python test_loops.py."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import looped  # noqa: E402


class TestLoops(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        layer = {"heads": [], "W1": rng.random((2, 3)), "b1": np.zeros(3), "W2": rng.random((3, 2)), "b2": np.zeros(2)}
        self.net = {"cfg": {"d_model": 2, "fields": ["char"], "alphabet": ["a", "b"], "layers": [{"heads": [], "d_ff": 3}],
                            "loops": {"const": 10 ** 15, "lin": 0, "div": 1, "log2": 0}},
                    "emb": [np.eye(2)], "layers": [layer], "W_out": np.eye(2), "b_out": np.zeros(2)}

    def test_given_loops(self):
        tokenize = lambda text: [[int(ch)] for ch in text]
        with self.assertRaisesRegex(RuntimeError, "refused"):       # the config's own loop count is over the cap
            looped.run(self.net, tokenize, "01")
        out, info = looped.run(self.net, tokenize, "01", R=2)
        self.assertEqual(info["R"], 2)
        T = np.array([[0], [1]])
        self.assertEqual(out, looped.emit(self.net, looped.forward_numpy(self.net, T, 2)))


if __name__ == "__main__":
    unittest.main()
