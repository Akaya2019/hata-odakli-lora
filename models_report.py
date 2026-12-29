"""Modellerin geliştirme tahminlerini soru kimliğine göre eşleştirir."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score

from common import read
from compare_dev import probabilities, write_csv
from e11 import crossfit, folds
from report import compare, load

ROOT = Path("runs/models")
KEYS = ["reference", *load(Path("models.json"))]
SEEDS = (42, 52, 62)


def paths(key, stage, seed):
    runs = Path("runs") if key == "reference" else ROOT / key / "runs"
    base = runs / "lambda1" if seed == 42 else runs / "E10" / str(seed)
    alt = runs / "E6" if seed == 42 else base / "E6"
    if stage == "cpu":
        return {"E0": [ROOT / key / "cpu/base"]}
    if stage == "variants":
        return {m: [base / "A", runs / m / "B", runs / m / "C"] for m in ("E7", "E8")}
    if stage == "cross":
        aux = runs / "E9" / str(seed)
        return {"E9": [base / "A", aux / "B", aux / "C"]}
    if stage == "rank":
        base = runs / "E13" / str(seed)
        alt = base / "E6"
    if stage == "expanded":
        base = alt = runs / "E12" / str(seed)
    result = {
        "E3": [base / "A", base / "B0", base / "C0"],
        "E6": [base / "A", alt / "B", alt / "C"],
    }
    if stage != "expanded":
        result["E4"] = [base / "A", base / "B", base / "C"]
    if stage == "core" and seed == 42:
        result.update(E0=[base / "base"], E1=[base / "A"], E2=[base / "long"])
    return result


def combine_base(rows, y, keys, folder):
    """Eşit ağırlıkları beş katlı çapraz doğrulamayla seçilen ağırlıklarla karşılaştırır."""
    probs = {k: probabilities(rows, ROOT / k / "cpu/base", "dev") for k in keys}
    records = []
    for size in range(2, len(keys) + 1):
        for group in combinations(keys, size):
            p = np.mean([probs[k] for k in group], axis=0)
            pred = p.argmax(1)
            records.append(
                {
                    "models": "+".join(group),
                    "correct": int((pred == y).sum()),
                    "macro_f1": float(f1_score(y, pred, average="macro")),
                    "all_wrong": int(
                        np.all([probs[k].argmax(1) != y for k in group], axis=0).sum()
                    ),
                }
            )
    write_csv(folder / "base_combinations.csv", records)
    vectors = np.stack([probs[k] for k in keys], axis=1)
    results, learned, _ = crossfit(vectors, y, folds(y))
    write_csv(
        folder / "model_weights.csv",
        [
            {
                "fold": r["fold"],
                "rule": r["rule"],
                **{k: r[col] for k, col in zip(keys, "ABC", strict=True)},
            }
            for r in learned
        ],
    )
    write_csv(
        folder / "model_rules.csv",
        [
            {
                "rule": rule,
                "correct": int((pred == y).sum()),
                "macro_f1": float(f1_score(y, pred, average="macro")),
                **compare(probs["q4"].argmax(1) == y, pred == y),
            }
            for rule, pred in results.items()
        ],
    )
    pair = (probs["reference"] + probs["q4"]).argmax(1)
    write_csv(folder / "two_qwen.csv", [compare(probs["q4"].argmax(1) == y, pair == y)])


def report(stage, keys=KEYS):
    rows = read("data/dev.jsonl")
    y = np.array([r["y"] for r in rows])
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    folder = ROOT / "comparison" / stage
    folder.mkdir(parents=True, exist_ok=True)
    if stage == "cpu":
        combine_base(rows, y, keys, folder)
    metrics, pairs, weights = [], [], []
    seeds = (42,) if stage in ("variants", "cpu") else SEEDS
    for seed in seeds:
        right = {}
        for key in keys:
            for method, files in paths(key, stage, seed).items():
                p = np.stack([probabilities(rows, f, "dev") for f in files], axis=1)
                preds = {"equal": p.mean(1).argmax(1)}
                if len(files) == 3:
                    preds, learned, _ = crossfit(p, y, folds(y))
                    weights.extend(
                        {"key": key, "seed": "" if stage == "cpu" else seed, "method": method, **w}
                        for w in learned
                    )
                for rule, pred in preds.items():
                    ok = pred == y
                    right[key, method, rule] = ok
                    metrics.append(
                        {
                            "key": key,
                            "seed": "" if stage == "cpu" else seed,
                            "method": method,
                            "rule": rule,
                            "correct": int(ok.sum()),
                            "wrong": int((~ok).sum()),
                            "accuracy_pct": int(ok.sum()) / 10,
                            "macro_f1": float(f1_score(y, pred, average="macro")),
                            "all_wrong": int((p.argmax(2) != y[:, None]).all(1).sum()),
                        }
                    )
        for a, b in combinations(right, 2):
            if a[2] != b[2] or (a[0] != b[0] and a[1] != b[1]):
                continue
            pairs.append(
                {
                    "seed": "" if stage == "cpu" else seed,
                    "rule": a[2],
                    "from": "/".join(a[:2]),
                    "to": "/".join(b[:2]),
                    **compare(right[a], right[b]),
                }
            )
    summary = []
    for key, method, rule in sorted({(m["key"], m["method"], m["rule"]) for m in metrics}):
        group = [m for m in metrics if (m["key"], m["method"], m["rule"]) == (key, method, rule)]
        scores = [m["accuracy_pct"] for m in group]
        summary.append(
            {
                "key": key,
                "method": method,
                "rule": rule,
                "n": len(scores),
                "mean": mean(scores),
                "sd": stdev(scores) if len(scores) > 1 else "",
                "macro_f1": mean(r["macro_f1"] for r in group),
            }
        )
        if rule == "equal":
            print(key, method, scores)
    for name, records in (
        ("metrics", metrics),
        ("summary", summary),
        ("paired", pairs),
        ("weights", weights),
    ):
        if records:
            write_csv(folder / (name + ".csv"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cpu", "core", "variants", "rank", "cross", "expanded"))
    report(parser.parse_args().stage)
