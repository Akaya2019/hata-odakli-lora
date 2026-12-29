"""Qwen3.5 doğrulukları, tohum tekrarları ve güven aralıkları."""

import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score

from lora.common import read
from lora.evaluation import compare, load, probabilities, write_csv
from lora.studies.capacity import decisions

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


def compare_models(seed, models):
    data = [evaluate(key, seed) for key in models]
    if models == ["q35", "q359"]:
        folder = ROOT / "comparison" / "q35"
        folder.mkdir(exist_ok=True, parents=True)
        write_csv(
            folder / f"{seed}.csv",
            [{"method": m, "rule": r, **compare(data[0][m, r], data[1][m, r])} for m, r in data[0]],
        )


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


def summarize():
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
