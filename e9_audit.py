"""E9 katlarını ve soru ağırlıklarını kayıtlı tahminlerle kontrol eder."""

import argparse
from pathlib import Path

import numpy as np

from common import align, read, save
from compare_dev import probabilities
from e10_report import SEEDS, locations
from report import load

ROOT = Path("runs/E9")


def validate_fit(folder, rows, seed, history=()):
    records = read(folder / "weights.jsonl")
    assert [r["id"] for r in records] == [r["id"] for r in rows]
    rate = np.mean(history, axis=0) if history else np.zeros(len(rows))
    raw = 1 + rate
    np.testing.assert_allclose([r["rate"] for r in records], rate)
    np.testing.assert_allclose([r["weight"] for r in records], raw / raw.mean())
    fit = load(folder / "training.json")
    assert fit["seed"] == seed and fit["epochs"] == 1 and fit["steps"] == len(rows) // 16


def mistakes(rows, predictions):
    return np.array([r["pred"] != r["y"] for r in align(rows, predictions)])


def partitions(rows):
    assignment = read(ROOT / "folds.jsonl")
    assert len(rows) == len(assignment) == 6000
    assert [r["id"] for r in rows] == [r["id"] for r in assignment]
    fold = {r["id"]: r["fold"] for r in assignment}
    assert len(fold) == 6000
    parts = [[r for r in rows if fold[r["id"]] == k] for k in range(3)]
    assert [len(p) for p in parts] == [2000] * 3
    assert set(fold).isdisjoint(r["id"] for r in read("data/dev.jsonl"))
    return fold, parts


def audit(seed):
    root = ROOT / str(seed)
    rows = read("data/train.jsonl")
    fold, parts = partitions(rows)
    shared, standard_b, _ = locations(seed)["E4"]
    settings = load(root / "settings.json")
    assert settings["config"] == load(shared.parent / "settings.json")["config"]
    assert settings["config"]["lambda"] == 1 and settings["shared_A"] == str(shared)
    validate_fit(shared, rows, seed)
    for i, part in enumerate(parts):
        validate_fit(root / f"inner_{i}", part, seed)
    assembled = {"A": [], "B": []}
    for k, held in enumerate(parts):
        subset = [r for r in rows if fold[r["id"]] != k]
        inner = []
        for i in range(3):
            if i == k:
                continue
            j = 3 - i - k
            probabilities(parts[j], root / f"inner_{i}", f"fold_{j}")
            inner.extend(read(root / f"inner_{i}" / f"fold_{j}.jsonl"))
        for member, collected in assembled.items():
            folder = root / f"{member}_{k}"
            history = [] if member == "A" else [mistakes(subset, inner)]
            validate_fit(folder, subset, seed + (member == "B"), history)
            probabilities(held, folder, "held")
            collected.extend(read(folder / "held.jsonl"))
    history = []
    result = {}
    for member, in_sample in (("A", shared), ("B", standard_b)):
        records = read(root / f"{member}_oof.jsonl")
        assert records == align(rows, assembled[member])
        wrong = mistakes(rows, records)
        history.append(wrong)
        standard = mistakes(rows, read(in_sample / "train.jsonl"))
        result[member] = {
            "oof_errors": int(wrong.sum()),
            "E4_training_errors": int(standard.sum()),
            "only_oof_wrong": int(sum(wrong & ~standard)),
            "only_E4_wrong": int(sum(~wrong & standard)),
        }
        target = "B" if member == "A" else "C"
        validate_fit(root / target, rows, seed + len(history), history)
    result["both_oof_wrong"] = int(sum(history[0] & history[1]))
    save(root / "audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    for seed in [args.seed] if args.seed else SEEDS:
        print(seed, audit(seed))
