import unittest

import numpy as np

from e11 import crossfit, folds, weight_grid


class WeightTests(unittest.TestCase):
    def test_grid(self):
        grid = weight_grid()
        self.assertEqual(len(np.unique(grid, axis=0)), 231)
        self.assertTrue((grid >= 0).all())
        np.testing.assert_allclose(grid.sum(1), 1)

    def test_unseen_labels(self):
        rng = np.random.default_rng(42)
        p = rng.dirichlet(np.ones(5), size=(100, 3))
        y = np.arange(100) % 5
        k = folds(y)
        self.assertEqual(np.bincount(k).tolist(), [20] * 5)
        first = crossfit(p, y, k)
        y[k == 2] = (y[k == 2] + 1) % 5
        second = crossfit(p, y, k)
        for rule in first[0]:
            np.testing.assert_array_equal(first[0][rule][k == 2], second[0][rule][k == 2])
        np.testing.assert_array_equal(first[2][k == 2], second[2][k == 2])

    def test_all_different(self):
        p = np.array([[[0.7, 0.2, 0.1, 0, 0], [0.2, 0.7, 0.1, 0, 0], [0.2, 0.1, 0.6, 0.1, 0]]] * 25)
        y = np.arange(25) % 5
        pred, _, _ = crossfit(p, y, folds(y))
        np.testing.assert_array_equal(pred["vote"], pred["equal"])
