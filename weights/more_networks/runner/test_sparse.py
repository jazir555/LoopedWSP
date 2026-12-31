"""Checks of the runner's sparse products. Run with python test_sparse.py."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import looped  # noqa: E402


class TestSparse(unittest.TestCase):
    def test_products(self):
        rng = np.random.default_rng(5)
        x = rng.integers(-9, 9, (7, 40)).astype(float)
        W = rng.integers(-9, 9, (40, 30)) * (rng.random((40, 30)) < 0.05) * 1.0
        W[:, [0, 13, 29]] = 0                                        # empty columns, first and last included
        for chunk in (1, 100, looped.CHUNK):
            with patch.object(looped, "CHUNK", chunk):
                np.testing.assert_array_equal(x @ looped.Sparse(W), x @ W)
        np.testing.assert_array_equal(x @ looped.Sparse(np.zeros((40, 3))), np.zeros((7, 3)))

    def test_choice(self):
        W = np.zeros((2 ** 12, 2 ** 12 + 1))
        W[3, 5] = 2.0
        self.assertIsInstance(looped._shrink(W), looped.Sparse)
        W[:, :5] = 1.0
        self.assertIs(looped._shrink(W), W)
        self.assertIsInstance(looped._shrink(np.zeros((9, 9))), np.ndarray)


if __name__ == "__main__":
    unittest.main()
