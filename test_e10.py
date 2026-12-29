import unittest

from e10_report import SEEDS, locations, summarize


class SeedComparison(unittest.TestCase):
    def test_sample_sd(self):
        result = summarize([78.0, 79.0, 80.0])
        self.assertEqual(result["mean"], 79.0)
        self.assertEqual(result["sample_sd"], 1.0)
        self.assertEqual(summarize([0.1, 0.1, 0.1])["sample_sd"], 0.0)

    def test_shared_a(self):
        for seed in SEEDS:
            paths = locations(seed)
            self.assertEqual(len({folders[0] for folders in paths.values()}), 1)
            self.assertEqual(len({path for folders in paths.values() for path in folders}), 7)
