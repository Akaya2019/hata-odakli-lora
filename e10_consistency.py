"""Farklı başlangıçlarda bazen doğru, bazen yanlış yanıtlanan soruları sayar."""

import argparse

import numpy as np

from common import read
from compare_dev import probabilities, write_csv
from e10_report import METHODS, ROOT, SEEDS, locations
from report import ensemble


def consistency(method, seeds):
    rows = read("data/dev.jsonl")
    gold = np.array([r["y"] for r in rows])
    predictions = []
    for seed in seeds:
        folders = locations(seed)[method]
        p = ensemble([probabilities(rows, f, "dev") for f in folders])
        predictions.append(p.argmax(1))
    pred = np.array(predictions)
    ok = pred == gold
    return {
        "method": method,
        "always_right": int(ok.all(0).sum()),
        "always_wrong": int((~ok).all(0).sum()),
        "sometimes_right": int((ok.any(0) & ~ok.all(0)).sum()),
        "different_letters": int((pred != pred[0]).any(0).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-two", action="store_true")
    args = parser.parse_args()
    seeds = SEEDS[:2] if args.first_two else SEEDS
    data = []
    for method in METHODS:
        if args.first_two and not (locations(52)[method][2] / "dev.json").exists():
            continue
        item = consistency(method, seeds)
        data.append(item)
        print(item)
    if not args.first_two:
        write_csv(ROOT / "consistency.csv", data)
