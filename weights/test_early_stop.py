"""Checks that stopping at a fixed point leaves the answer unchanged. Run with python test_early_stop.py."""
import unittest
from unittest.mock import patch

import numpy as np

import run

MAZE = "#######\n#S    #\n# ### #\n#   # #\n### # #\n#    G#\n#######"


class TestEarlyStop(unittest.TestCase):
    def loops_run(self, net, toks, R, caches=None):
        calls = []
        layer = run.layer
        with patch.object(run, "layer", lambda *a: calls.append(1) or layer(*a)):
            logits = run.forward(net, toks, 0, R, caches)
        return logits, len(calls) // len(net["layers"])

    def test_same_logits_in_fewer_loops(self):
        for name, text in (("maze", MAZE), ("boolean_expressions", "( ( False ) ) or ( True ) is")):
            net = run.load(name)
            toks = run.prompt(name, net["cfg"]["io"], text)
            R = run.loops(net["cfg"]["loops"], len(toks), len(toks))
            stopped, n = self.loops_run(net, toks, R)
            with patch.object(np, "array_equal", lambda a, b: False):           # never stop
                full, every = self.loops_run(net, toks, R)
            np.testing.assert_array_equal(stopped, full)
            self.assertEqual(every, R)
            self.assertLess(n, R / 2)

    def test_caches_are_filled_for_every_loop(self):
        net = run.load("maze")
        toks = run.prompt("maze", net["cfg"]["io"], MAZE)
        caches = [[run.Cache() for _ in net["layers"]] for _ in range(60)]
        self.assertEqual(self.loops_run(net, toks, 60, caches)[1], 60)
        self.assertTrue(all(c.n == len(toks) for loop in caches for c in loop))


if __name__ == "__main__":
    unittest.main()
