"""Checks against the released weights. Run with python test_run.py."""
import unittest
from unittest.mock import patch

import numpy as np

import run


class TestMazeInput(unittest.TestCase):
    def test_square(self):
        io = run.load("maze")["cfg"]["io"]
        want = run.prompt("maze", io, "####\n#S  \n# G#\n####")
        for text in ("####\n#S\n# G#\n####", "####\n#S  \n# G#\n####\n\n", "#####S  # G#####"):
            self.assertEqual(run.prompt("maze", io, text), want)
        for text in ("#######\n#S   G#\n#######", "###\n#S#\n# #\n#G#\n###", "#####S  # G#####  "):
            with self.assertRaises(ValueError, msg=text):
                run.prompt("maze", io, text)


class TestPrefill(unittest.TestCase):
    def test_attention_chunks(self):
        rng = np.random.default_rng(7)
        q, k, v = [rng.standard_normal(shape) for shape in ((7, 3), (10, 3), (10, 5))]
        for causal in (False, True):
            # Three cached keys, then seven new rows. Force a partial last chunk.
            ends = range(4, 11) if causal else [10] * len(q)
            expected = [run.softmax(row @ k[:end].T / np.sqrt(3)) @ v[:end] for row, end in zip(q, ends)]
            with patch.object(run, "MAX_SCORES", 30):
                np.testing.assert_allclose(run.attend(q, k, v, causal), expected, atol=1e-13)

    def test_chains_input(self):
        net = run.load("chains")
        io = net["cfg"]["io"]
        for text, want in (("x3 = 7; x5 = x3 + 4; x9 = x5 - 2; ? x9", "9"), ("x0 = 0; x63 = x0 + 99; ? x63", "99")):
            toks = run.prompt("chains", io, text)
            self.assertEqual(run.answer("chains", io, run.generate(net, toks)), want)
            self.assertEqual(run.truth("chains", toks, io), want)
        for text in ("x3 = 7; x5 = x3 + 104; ? x5",         # the offset table would read + 104 as - 4
                     "x3 = 7; x5 = x3 * 4; ? x5", "x3 = 100; ? x3", "x64 = 5; ? x64", "x3 = 5; ? x4",
                     "x3 = 5; x3 = 9; ? x3", "x3 = 5; x4 = 6"):
            with self.assertRaises(ValueError, msg=text):
                run.prompt("chains", io, text)

    def test_parity(self):
        net = run.load("parity")
        io = net["cfg"]["io"]
        for bits in ("1", "0011101", "10" * 19):
            toks = run.prompt("parity", io, bits)
            with patch.object(run, "MAX_SCORES", 100):
                gen = run.generate(net, toks)
            self.assertEqual(run.answer("parity", io, gen), run.truth("parity", toks, io))

    def test_input_symbols(self):
        parity, graph = (run.load(name)["cfg"]["io"] for name in ("parity", "graph"))
        self.assertEqual(run.prompt("parity", parity, "01"), [[2], [0], [1]])
        self.assertEqual(run.prompt("graph", graph, "0>63 ? 0 63")[-1], [2, 0, 63])
        for bits in ("0120", "013", "0 1"):                 # 2 is the id of the begin token
            with self.assertRaisesRegex(ValueError, "0s and 1s"):
                run.prompt("parity", parity, bits)
        for text in ("0>-1 63>2 ? 0 2", "0>64 ? 0 64", "0>1 ? 0 64"):
            with self.assertRaisesRegex(ValueError, "from 0 to 63"):
                run.prompt("graph", graph, text)

    def test_cached_decoding(self):
        for name, n in (("checker", 4), ("hanoi", 5)):
            net = run.load(name)
            io = net["cfg"]["io"]
            toks = run.prompt(name, io, str(n))
            with patch.object(run, "MAX_SCORES", 32):
                gen = run.generate(net, toks)
            valid, goal, moves, best = run.check(name, n, io, gen)
            self.assertTrue(valid and goal)
            self.assertEqual(moves, best)


class TestSizes(unittest.TestCase):
    def test_puzzle_sizes(self):
        for name, most in (("hanoi", 20), ("checker", 40)):
            io = run.load(name)["cfg"]["io"]
            for n in (1, most):
                self.assertTrue(run.prompt(name, io, str(n)))
            for n in (-1, 0, most + 1):
                with self.assertRaisesRegex(ValueError, f"from 1 to {most}, got {n}"):
                    run.prompt(name, io, str(n))

    def test_random_sizes(self):
        for name, least, most in (("maze", 5, 128), ("graph", 2, 64), ("parity", 1, 4095), ("chains", 0, 63)):
            cfg = run.load(name)["cfg"]
            for n in (least, most):
                self.assertLessEqual(len(run.prompt(name, cfg["io"], run.random_input(name, n))), cfg["max_tokens"])
            for n in (least - 1, most + 1):
                with self.assertRaisesRegex(ValueError, f"from {least} to {most}, got {n}"):
                    run.random_input(name, n)
        with self.assertRaisesRegex(ValueError, "not hanoi"):
            run.random_input("hanoi", 3)


if __name__ == "__main__":
    unittest.main()
