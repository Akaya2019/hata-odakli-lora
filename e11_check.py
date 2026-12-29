"""Aynı tahminleri farklı katlara bölerek ağırlık seçiminin ne kadar değiştiğini ölçer."""

import numpy as np

from common import read
from compare_dev import probabilities, write_csv
from e10_report import SEEDS, locations
from e11 import METHODS, ROOT, crossfit, folds

rows = read("data/dev.jsonl")
gold = np.array([r["y"] for r in rows])
output = []
for seed in SEEDS:
    paths = locations(seed)
    base = ROOT.parent / "E9" / str(seed)
    paths["E9"] = (paths["E4"][0], base / "B", base / "C")
    for method, folders in paths.items():
        p = np.stack([probabilities(rows, f, "dev") for f in folders], axis=1)
        for split_seed in range(42, 52):
            pred, _, _ = crossfit(p, gold, folds(gold, split_seed))
            output.append(
                {
                    "seed": seed,
                    "method": method,
                    "split_seed": split_seed,
                    "net": int(sum(pred["E11"] == gold) - sum(pred["equal"] == gold)),
                }
            )
write_csv(ROOT / "sensitivity.csv", output)
for name in METHODS:
    total = [
        sum(r["net"] for r in output if r["method"] == name and r["split_seed"] == s)
        for s in range(42, 52)
    ]
    print(name, total, "mean pp", np.mean(total) / 30)
