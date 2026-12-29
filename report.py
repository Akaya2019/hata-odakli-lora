"""Puanlama çıktılarından ortalamalar, eşleşmiş hata analizi ve grafik."""

import argparse
import csv
import io
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from common import align, read, save


def ensemble(vectors):
    p = np.asarray(vectors)
    if p.shape[-1] != 5 or np.any(p < 0) or not np.allclose(p.sum(-1), 1, atol=1e-6):
        raise ValueError("Olasılık dağılımı geçersiz")
    return p.mean(0)


def compare(first, second):
    a = int(sum(first & ~second))
    b = int(sum(~first & second))
    return {
        "both_right": int(sum(first & second)),
        "both_wrong": int(sum(~first & ~second)),
        "lost": a,
        "fixed": b,
        "net": b - a,
        "pp": 100 * (b - a) / len(first),
        "mcnemar": binomtest(b, a + b).pvalue if a + b else 1.0,
    }


def load(file):
    return json.loads(file.read_text())


def report(root, split):
    rows = read(f"data/{split}.jsonl")
    if load(root / "settings.json")["smoke"]:
        rows = rows[:12]
    out = root / split
    out.mkdir(exist_ok=True)
    members = {
        "E0": ["base"],
        "E1": ["A"],
        "E2": ["long"],
        "E3": ["A", "B0", "C0"],
        "E4": ["A", "B", "C"],
        "A+B": ["A", "B"],
        "A+B0": ["A", "B0"],
    }
    singles = ["base", "A", "B0", "C0", "B", "C", "long"]
    members.update({m: [m] for m in singles})
    preds, times, fits = {}, {}, {}
    for m in singles:
        pred = align(rows, read(root / m / f"{split}.jsonl"))
        preds[m] = [r["p"] for r in pred]
        assert np.array_equal(np.argmax(preds[m], axis=1), [r["pred"] for r in pred])
        times[m] = load(root / m / f"{split}.json")
        fits[m] = load(root / m / "training.json") if m != "base" else {"seconds": 0, "peak_MiB": 0}
    gold = np.array([r["y"] for r in rows])
    correct, metrics = {}, []
    for name, group in members.items():
        p = ensemble([preds[m] for m in group])
        y = p.argmax(1)
        correct[name] = y == gold
        if len(group) > 1:
            save(
                out / f"{name}.jsonl",
                [
                    {
                        "id": r["id"],
                        "choices": r["choices"],
                        "y": r["y"],
                        "pred": int(t),
                        "p": v.tolist(),
                    }
                    for r, t, v in zip(rows, y, p)
                ],
            )
        # C'nin tekrar puanlaması yalnızca tanı amaçlıdır.
        history = {"E4": ["A", "B"], "A+B": ["A"]}.get(name, [])
        extra = sum(load(root / m / "train.json")["seconds"] for m in history)
        metrics.append(
            {
                "model": name,
                "correct": int(sum(y == gold)),
                "wrong": int(sum(y != gold)),
                "accuracy": float(np.mean(y == gold)),
                "macro_f1": f1_score(gold, y, labels=range(5), average="macro", zero_division=0),
                "fit_s": sum(fits[m]["seconds"] for m in group),
                "rescore_s": extra,
                "total_s": sum(fits[m]["seconds"] for m in group) + extra,
                "peak_MiB": max(max(fits[m]["peak_MiB"], times[m]["peak_MiB"]) for m in group),
                "ms_per_question": sum(times[m]["ms"] for m in group),
            }
        )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=metrics[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(metrics)
    path = out / "metrics.csv"
    if path.exists() and path.read_text() != stream.getvalue():
        raise FileExistsError(path)
    path.write_text(stream.getvalue())
    print(stream.getvalue())
    pairs = {f"{a}_{b}": compare(correct[a], correct[b]) for a, b in combinations(correct, 2)}
    save(out / "pairs.json", pairs)
    print(pairs["E3_E4"])
    for name in ("E3", "E4"):
        group = members[name]
        counts = np.sum([~correct[m] for m in group], axis=0)
        save(out / f"{name}_errors.json", {"hist": np.bincount(counts, minlength=4).tolist()})
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    values = [100 * m["accuracy"] for m in metrics[:5]]
    bars = ax.bar(
        ["Temel", "Tek LoRA", "Üç epoch", "Bağımsız", "Hata odaklı"],
        values,
        color=["#738394"] * 3 + ["#17456b", "#098476"],
    )
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(
        ylim=(0, 100),
        ylabel="Doğruluk (%)",
        title=("Teknik deneme · " if len(rows) < 500 else "") + f"{split} · {len(rows)} soru",
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "accuracy.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("split", choices=["dev", "final"])
    args = parser.parse_args()
    report(Path("runs") / args.run, args.split)
