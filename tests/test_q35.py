import unittest
from pathlib import Path

import numpy as np

from lora.common import read
from lora.evaluation import load
from lora.models.qwen_results import METHODS, ROOT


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

        from lora.models.qwen_results import OUT, SEEDS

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
