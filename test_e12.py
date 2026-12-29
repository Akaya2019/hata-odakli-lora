import unittest

from common import read
from e12_report import SEEDS, members, verify_data
from prepare import key


class DataComparison(unittest.TestCase):
    def test_split(self):
        old, train, dev = verify_data()
        holdout = read("runs/E12/data/holdout.jsonl")
        self.assertEqual((len(old), len(train), len(dev), len(holdout)), (6000, 8000, 1000, 740))
        rows = train + dev + holdout + read("data/final.jsonl")
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({key(r) for r in rows}), len(rows))

    def test_shared_member(self):
        for seed in SEEDS:
            independent, weighted = members(seed, "E3"), members(seed, "E6")
            self.assertEqual(set(independent) & set(weighted), {independent[0]})
            self.assertEqual(len(set(independent + weighted)), 5)
