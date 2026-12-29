"""Tek koşuluk E2 sonucunu üç kez tekrarlanan deneylerden ayrı raporlar."""

import csv
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score

from common import read
from compare_dev import probabilities, write_csv
from q35_report import ROOT, evaluate, load
from report import compare

OUT = ROOT / "comparison/q35/repeat"
SEEDS = (42, 52, 62)
TRIPLES = ("E3", "E4", "E6")


def long_run(key, train, dev, gold):
    folder = ROOT / key / "42/long"
    fit = load(folder / "training.json")
    assert (fit["seed"], fit["steps"], fit["epochs"]) == (42, 1125, 3)
    assert fit["trainable"] == load(folder.parent / "A/training.json")["trainable"]
    weights = read(folder / "weights.jsonl")
    assert [w["id"] for w in weights] == [r["id"] for r in train]
    assert all(w["rate"] == 0 and w["weight"] == 1 for w in weights)
    pred = probabilities(dev, folder, "dev").argmax(1)
    ok = pred == gold
    row = {
        "model": key,
        "seed": 42,
        "method": "E2",
        "correct": int(ok.sum()),
        "wrong": int((~ok).sum()),
        "accuracy_pct": float(ok.sum() / 10),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "fit_s": fit["seconds"],
        "ms": load(folder / "dev.json")["ms"],
        "peak_MiB": fit["peak_MiB"],
    }
    return row, ok


def interval(delta):
    # Aynı sorunun üç tekrarı tek örnek sayılır.
    question = np.mean(delta, axis=0) * 100
    rng = np.random.default_rng(42)
    samples = rng.choice(question, size=(20000, len(question))).mean(1)
    return np.percentile(samples, [2.5, 97.5])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    gold = np.array([r["y"] for r in dev])
    long_metrics, first, summary, paired = [], [], [], []
    for key in ("q35", "q359"):
        root = ROOT / key
        row, control = long_run(key, train, dev, gold)
        long_metrics.append(row)
        rights, records = {}, []
        ref = load(root / "42/settings.json")
        for seed in SEEDS:
            settings = load(root / str(seed) / "settings.json")
            settings["config"]["seed"] = 42
            assert settings == ref
            rights[seed] = evaluate(key, seed)
            with (root / str(seed) / "metrics.csv").open() as f:
                records.extend(csv.DictReader(f))
        for method in ("E1", *TRIPLES):
            first.append(
                {
                    "model": key,
                    "from": "E2",
                    "to": method,
                    **compare(control, rights[42][method, "equal"]),
                }
            )
        for rule in ("equal", "vote"):
            for method in TRIPLES:
                group = [r for r in records if r["method"] == method and r["rule"] == rule]
                assert [int(r["seed"]) for r in group] == list(SEEDS)
                scores = [float(r["accuracy_pct"]) for r in group]
                summary.append(
                    {
                        "model": key,
                        "rule": rule,
                        "method": method,
                        **{f"n{s}": int(r["correct"]) for s, r in zip(SEEDS, group)},
                        "mean_pct": mean(scores),
                        "sd_pp": stdev(scores),
                        **{
                            k: mean(float(r[k]) for r in group)
                            for k in ("macro_f1", "all_wrong", "total_s", "ms")
                        },
                    }
                )
                if method == "E3":
                    continue
                delta = [
                    rights[s][method, rule].astype(int) - rights[s]["E3", rule].astype(int)
                    for s in SEEDS
                ]
                lo, hi = interval(delta)
                paired.append(
                    {
                        "model": key,
                        "rule": rule,
                        "method": method,
                        "reference": "E3",
                        **{f"net{s}": int(d.sum()) for s, d in zip(SEEDS, delta)},
                        "mean_pp": 100 * np.mean(delta),
                        "low": lo,
                        "high": hi,
                    }
                )
    for name, rows in (
        ("e2", long_metrics),
        ("vs_e2", first),
        ("summary", summary),
        ("paired", paired),
    ):
        write_csv(OUT / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
