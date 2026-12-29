import unittest

import numpy as np

from e10_report import SEEDS, locations
from e13_report import ROOT, decisions


class RankComparison(unittest.TestCase):
    def test_locations(self):
        for seed in SEEDS:
            paths = locations(seed, ROOT)
            self.assertEqual(len({p[0] for p in paths.values()}), 1)
            distinct = {f for p in paths.values() for f in p}
            self.assertEqual(len(distinct), 7)
            self.assertTrue(all(f.is_relative_to(ROOT / str(seed)) for f in distinct))
            self.assertTrue(distinct.isdisjoint(f for p in locations(seed).values() for f in p))

    def test_rules(self):
        vectors = np.array(
            [
                [[0.51, 0.49, 0, 0, 0], [0.6, 0.4, 0, 0, 0]],
                [[0.51, 0.49, 0, 0, 0], [0.1, 0.9, 0, 0, 0]],
                [[0, 1, 0, 0, 0], [0, 0.3, 0.7, 0, 0]],
            ]
        )
        p, pred = decisions(vectors)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertEqual(pred["equal"].tolist(), [1, 1])
        self.assertEqual(pred["vote"].tolist(), [0, 1])
