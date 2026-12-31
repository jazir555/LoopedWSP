"""Checks that stopping at a fixed point leaves the answer unchanged. Run with python test_early_stop.py."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import looped  # noqa: E402

NETS = os.path.dirname(HERE)


class TestEarlyStop(unittest.TestCase):
    def test_same_logits_in_fewer_loops(self):
        for name in ("clrs_lcs_length", "clrs_scc"):
            net = looped.load(os.path.join(NETS, name))
            with open(os.path.join(NETS, name, "example_input.txt"), encoding="utf-8", newline="") as f:
                T = looped.tokens(net, looped.load_tokenizer(os.path.join(NETS, name)), f.read())
            R = looped.loops(net["cfg"]["loops"], len(T))
            calls = []
            attend = looped._attend_np
            with patch.object(looped, "_attend_np", lambda *a: calls.append(1) or attend(*a)):
                stopped = looped.forward_numpy(net, T, R)
                n = len(calls)
                with patch.object(np, "array_equal", lambda a, b: False):       # never stop
                    full = looped.forward_numpy(net, T, R)
            np.testing.assert_array_equal(stopped, full)
            self.assertLess(n, len(calls) - n)

    def test_moving_state_runs_every_loop(self):
        layer = {"heads": [], "W1": np.zeros((1, 1)), "b1": np.zeros(1), "W2": np.zeros((1, 1)), "b2": np.ones(1)}
        net = {"emb": [np.zeros((1, 1))], "layers": [layer], "W_out": np.eye(1), "b_out": np.zeros(1)}
        self.assertEqual(looped.forward_numpy(net, np.zeros((1, 1), int), 7), 7)


if __name__ == "__main__":
    unittest.main()
