"""E12 geliştirme sonuçları ve aynı tohumlardaki 6.000 soru kontrolü."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np

from common import read
from compare_dev import write_csv
from e10_report import SEEDS, check_training, summarize
from e13_report import RULES, evaluate, measure
from report import compare, load

ROOT = Path("runs/E12")
METHODS = ("E3", "E6")


def verify_data():
    data = ROOT / "data"
    lock = load(ROOT / "split_lock.json")
    for name in ("train.jsonl", "dev.jsonl", "holdout.jsonl", "stats.json"):
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != lock[name]:
            raise ValueError(f"Bölüm değişti {name}")
    train, dev = read(data / "train.jsonl"), read(data / "dev.jsonl")
    old = read("data/train.jsonl")
    assert len(train) == 8000 and train[:6000] == old
    assert len(dev) == 1000 and dev == read("data/dev.jsonl")
    assert len({r["id"] for r in train + dev}) == 9000
    return old, train, dev


def members(seed, method):
    root = ROOT / str(seed)
    names = ("A", "B0", "C0") if method == "E3" else ("A", "B", "C")
    return tuple(root / name for name in names)


def report(seeds):
    old, train, dev = verify_data()
    gold = np.array([r["y"] for r in dev])
    metrics, changes = [], []
    for seed in seeds:
        right = {}
        for method in METHODS:
            folders = members(seed, method)
            check_training(seed, method, folders, train, expanded=True)
            for size, (rows, pred) in [
                (6000, evaluate(seed, method, 8, old, dev)),
                (8000, measure(seed, method, 8, folders, dev, ROOT)),
            ]:
                for r in rows:
                    metrics.append({"size": size, **r})
                    rule = r["rule"]
                    right[size, method, rule] = pred[rule] == gold
                print(seed, method, size, [r["correct"] for r in rows])
        for rule in RULES:
            for label, base, new in [
                ("E3 8000-6000", (6000, "E3"), (8000, "E3")),
                ("E6 8000-6000", (6000, "E6"), (8000, "E6")),
                ("6000 E6-E3", (6000, "E3"), (6000, "E6")),
                ("8000 E6-E3", (8000, "E3"), (8000, "E6")),
            ]:
                changes.append(
                    {
                        "seed": seed,
                        "rule": rule,
                        "contrast": label,
                        **compare(right[base + (rule,)], right[new + (rule,)]),
                    }
                )
    if seeds != SEEDS:
        return
    summary = []
    for rule in RULES:
        for method in METHODS:
            for size in (6000, 8000):
                group = [
                    r
                    for r in metrics
                    if (r["rule"], r["method"], r["size"]) == (rule, method, size)
                ]
                summary.append(
                    {
                        "rule": rule,
                        "method": method,
                        "size": size,
                        **summarize([r["accuracy_pct"] for r in group]),
                        **{
                            k: mean(r[k] for r in group)
                            for k in ("macro_f1", "total_s", "peak_MiB", "ms_per_question")
                        },
                    }
                )
    for name, records in (("metrics", metrics), ("changes", changes), ("summary", summary)):
        write_csv(ROOT / f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    seed = parser.parse_args().seed
    report((seed,) if seed else SEEDS)
