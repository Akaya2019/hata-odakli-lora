import unittest
from pathlib import Path

import numpy as np

from lora.data import read
from lora.evaluation import load
from lora.qwen import METHODS, ROOT


class Qwen35Tests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(METHODS["E3"][0], METHODS["E4"][0])
        self.assertEqual(METHODS["E4"][0], METHODS["E6"][0])
        self.assertEqual(len({f for v in METHODS.values() for f in v}), 8)

    def test_data_and_targets(self):
        for key in ("q35", "q359"):
            path = ROOT / key
            if not (path / "probe_16/ok.json").exists():
                self.skipTest("Bellek denemesi henüz tamamlanmadı")
            cfg = load(path / "weights/config.json")["text_config"]
            settings = load(path / "42/settings.json")
            self.assertFalse(load(path / "data/stats.json")["enable_thinking"])
            self.assertEqual(
                load(path / "probe_16/ok.json")["targets"],
                2 * cfg["layer_types"].count("full_attention"),
            )
            self.assertEqual(settings["config"]["nf4"], key == "q359")
            for split in ("train", "dev"):
                old = read(Path("data") / f"{split}.jsonl")
                new = read(path / "data" / f"{split}.jsonl")
                for a, b in zip(old, new, strict=True):
                    a.pop("tokens")
                    b.pop("tokens")
                    self.assertEqual(a, b)

    def test_results(self):
        import csv

        for key in ("q35", "q359"):
            path = ROOT / key / "42"
            if not (path / "metrics.csv").exists():
                self.skipTest("Ölçümler henüz tamamlanmadı")
            with (path / "metrics.csv").open() as f:
                results = list(csv.DictReader(f))
            self.assertEqual(len(results), 8)
            for method, files in METHODS.items():
                rows = [read(path / file / "dev.jsonl") for file in files]
                expected = next(
                    int(r["correct"])
                    for r in results
                    if r["method"] == method and r["rule"] == "equal"
                )
                p = np.mean([[r["p"] for r in batch] for batch in rows], axis=0)
                self.assertEqual(expected, int((p.argmax(1) == [r["y"] for r in rows[0]]).sum()))

    def test_repeat_summary(self):
        import csv
        from statistics import mean, stdev

        from lora.qwen import OUT, SEEDS

        if not (OUT / "summary.csv").exists():
            self.skipTest("Tohum tekrarları henüz tamamlanmadı")
        with (OUT / "summary.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 12)
        for r in records:
            scores = []
            for seed in SEEDS:
                folder = ROOT / r["model"] / str(seed)
                files = METHODS[r["method"]]
                batches = [read(folder / name / "dev.jsonl") for name in files]
                correct = 0
                for sample in zip(*batches, strict=True):
                    self.assertEqual(len({x["id"] for x in sample}), 1)

                    def score(j, sample=sample, rule=r["rule"]):
                        votes = sum(x["pred"] == j for x in sample) if rule == "vote" else 0
                        return votes, sum(x["p"][j] for x in sample)

                    correct += max(range(5), key=score) == sample[0]["y"]
                self.assertEqual(correct, int(r[f"n{seed}"]))
                scores.append(correct / 10)
            self.assertAlmostEqual(mean(scores), float(r["mean_pct"]))
            self.assertAlmostEqual(stdev(scores), float(r["sd_pp"]))

    def test_published_test_scores(self):
        import csv
        from statistics import mean, stdev

        folder = Path("results/commonsenseqa/qwen35/test")
        with (folder / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        means = {}
        for row in rows:
            self.assertEqual(int(row["n"]), 1221)
            counts = [int(row[k]) for k in ("n42", "n52", "n62") if row[k]]
            self.assertEqual(len(counts), 1 if row["method"] in ("E0", "E2") else 3)
            rates = [100 * n / 1221 for n in counts]
            self.assertAlmostEqual(mean(rates), float(row["mean_pct"]))
            if len(rates) > 1:
                self.assertAlmostEqual(stdev(rates), float(row["sd_pp"]))
            means[row["model"], row["method"]] = mean(rates)
        with (folder / "paired.csv").open() as f:
            pairs = list(csv.DictReader(f))
        self.assertEqual(len(pairs), 4)
        for row in pairs:
            diff = means[row["model"], row["method"]] - means[row["model"], "E3"]
            self.assertAlmostEqual(diff, float(row["mean_pp"]))

    def test_predictions_against_test_table(self):
        import csv

        from lora.qwen import TEST, test_members

        if not (TEST / "summary.csv").exists():
            self.skipTest("Test tahminleri yok")
        with (TEST / "summary.csv").open() as f:
            results = {(r["model"], r["method"]): r for r in csv.DictReader(f)}
        gold = read("data/final.jsonl")
        self.assertEqual(len(gold), 1221)
        for model in ("q35", "q359"):
            for seed, method, names in test_members():
                batches = [read(ROOT / model / str(seed) / n / "test.jsonl") for n in names]
                correct = 0
                for row, *members in zip(gold, *batches, strict=True):
                    self.assertTrue(all(p["id"] == row["id"] for p in members))
                    scores = [sum(v) for v in zip(*(p["p"] for p in members), strict=True)]
                    correct += scores.index(max(scores)) == row["y"]
                self.assertEqual(correct, int(results[model, method][f"n{seed}"]))
