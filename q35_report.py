"""Qwen3.5 deneylerinde soru ağırlıklarını denetler ve geliştirme sonuçlarını karşılaştırır."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import read
from compare_dev import probabilities, write_csv
from e13_report import decisions
from report import compare, load

ROOT = Path("runs/models")
METHODS = {
    "E0": ["base"],
    "E1": ["A"],
    "E3": ["A", "B0", "C0"],
    "E4": ["A", "B", "C"],
    "E6": ["A", "E6/B", "E6/C"],
}


def audit(files, method, train, seed):
    y = np.array([r["y"] for r in train])
    strength = {"E4": 1, "E6": 0.5}.get(method, 0)
    errors = np.zeros(len(train))
    fit_s = rescore_s = peak = count = 0
    for i, folder in enumerate(files):
        if method == "E0":
            break
        fit = load(folder / "training.json")
        assert fit["seed"] == seed + i and fit["steps"] == 375 and fit["epochs"] == 1
        fit_s += fit["seconds"]
        peak = max(peak, fit["peak_MiB"])
        count = fit["trainable"]
        records = read(folder / "weights.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in train]
        rate = errors / max(i, 1)
        raw = 1 + strength * rate
        np.testing.assert_allclose([r["rate"] for r in records], rate)
        np.testing.assert_allclose([r["weight"] for r in records], raw / raw.mean())
        if strength and i < 2:
            errors += probabilities(train, folder, "train").argmax(1) != y
            rescore_s += load(folder / "train.json")["seconds"]
    return {
        "fit_s": fit_s,
        "rescore_s": rescore_s,
        "total_s": fit_s + rescore_s,
        "trainable": count,
        "peak_MiB": peak,
    }


def evaluate(key, seed):
    root = ROOT / key / str(seed)
    cfg = load(root / "settings.json")["config"]
    assert cfg["seed"] == seed and cfg["train"] == 6000 and cfg["rank"] == 8
    assert cfg["micro"] * cfg["accum"] == 16 and cfg["nf4"] == (key == "q359")
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    gold = np.array([r["y"] for r in dev])
    assert len(dev) == 1000 and len(train) == 6000
    metrics, pairs, right = [], [], {}
    for method, names in METHODS.items():
        if method == "E0" and seed != 42:
            continue
        files = [root / name for name in names]
        costs = audit(files, method, train, seed)
        p = np.stack([probabilities(dev, f, "dev") for f in files])
        pred = {"equal": p[0].argmax(1)} if len(names) == 1 else decisions(p)[1]
        for rule, choice in pred.items():
            ok = choice == gold
            right[method, rule] = ok
            metrics.append(
                {
                    "model": cfg["model"],
                    "seed": seed,
                    "method": method,
                    "rule": rule,
                    "correct": int(ok.sum()),
                    "wrong": int((~ok).sum()),
                    "accuracy_pct": int(ok.sum()) / 10,
                    "macro_f1": f1_score(gold, choice, average="macro"),
                    "all_wrong": int((p.argmax(2) != gold).all(0).sum()),
                    "ms": sum(load(f / "dev.json")["ms"] for f in files),
                    **costs,
                }
            )
            if method in ("E4", "E6"):
                pairs.append({"method": method, "rule": rule, **compare(right["E3", rule], ok)})
            print(key, seed, method, rule, int(ok.sum()))
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "paired.csv", pairs)
    return right


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=["q35", "q359"], default=["q35", "q359"])
    args = parser.parse_args()
    data = [evaluate(key, args.seed) for key in args.models]
    if args.models == ["q35", "q359"]:
        folder = ROOT / "comparison" / "q35"
        folder.mkdir(exist_ok=True, parents=True)
        write_csv(
            folder / f"{args.seed}.csv",
            [{"method": m, "rule": r, **compare(data[0][m, r], data[1][m, r])} for m, r in data[0]],
        )
