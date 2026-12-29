import unittest

from variants_dev import error_score


class ErrorScoreTests(unittest.TestCase):
    def test_correct(self):
        row = {"p": [0.5, 0.2, 0.1, 0.1, 0.1], "y": 0, "pred": 0}
        for method in ("E6", "E7", "E8"):
            self.assertEqual(error_score(row, method), 0.0)

    def test_rank_and_margin(self):
        near = {"p": [0.47, 0.45, 0.04, 0.03, 0.01], "y": 1, "pred": 0}
        far = {"p": [0.94, 0.02, 0.02, 0.01, 0.01], "y": 4, "pred": 0}
        self.assertEqual(error_score(near, "E6"), error_score(far, "E6"))
        self.assertEqual(error_score(near, "E7"), 1)
        self.assertEqual(error_score(far, "E7"), 0.25)
        self.assertAlmostEqual(error_score(near, "E8"), 0.98)
        self.assertAlmostEqual(error_score(far, "E8"), 0.07)

    def test_top_tie(self):
        row = {"p": [0.4, 0.4, 0.1, 0.05, 0.05], "y": 1, "pred": 0}
        self.assertEqual(error_score(row, "E7"), 0.25)
        self.assertEqual(error_score(row, "E8"), 1.0)
