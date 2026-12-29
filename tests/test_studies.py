import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lora.common import read, save
from lora.data import key
from lora.studies.capacity import ROOT, decisions
from lora.studies.crossfit import (
    FOLDS,
    errors,
    inner_predictions,
    partitions,
    split_folds,
)
from lora.studies.expanded import members, verify_data
from lora.studies.seeds import SEEDS, locations, summarize
from lora.studies.stacking import crossfit, folds, weight_grid
from lora.studies.variants import error_score


class CrossFitTests(unittest.TestCase):
    @unittest.skipUnless(Path("runs/E9/folds.jsonl").exists(), "Gerekli veri henüz üretilmedi")
    def test_disjoint_folds(self):
        rows = read("data/train.jsonl")
        mapping, parts = partitions(rows)
        self.assertEqual([mapping[r["id"]] for r in rows], split_folds(rows).tolist())
        for part in parts:
            self.assertEqual(len(part), 2000)

    def test_no_indirect_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in FOLDS:
                folder = root / f"inner_{i}"
                folder.mkdir()
                for j in FOLDS:
                    if i != j:
                        save(folder / f"fold_{j}.jsonl", [{"train": i, "scored": j}])
            for k in FOLDS:
                pairs = inner_predictions(root, k)
                self.assertEqual({r["scored"] for r in pairs}, set(FOLDS) - {k})
                for pair in pairs:
                    self.assertEqual({pair["train"], pair["scored"], k}, set(FOLDS))

    def test_matching(self):
        rows = [{"id": k, "y": k, "choices": ["a", "b"]} for k in range(2)]
        preds = [{**r, "pred": 0} for r in rows[::-1]]
        self.assertEqual(errors(rows, preds), [False, True])
        with self.assertRaises(ValueError):
            errors(rows, preds[:1])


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


class DataComparison(unittest.TestCase):
    @unittest.skipUnless(Path("runs/E12/split_lock.json").exists(), "Gerekli veri henüz üretilmedi")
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
