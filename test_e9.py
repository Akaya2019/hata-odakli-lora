import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from common import read, save
from e9_audit import partitions
from e9_train import FOLDS, errors, inner_predictions, split_folds


class CrossFitTests(unittest.TestCase):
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
