"""Olasılık ortalaması, eşlenmiş ölçümler ve doğrulama."""

import csv
import hashlib
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from lora.common import CFG, align, read, save, source_files

matplotlib.use("Agg")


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


def probabilities(rows, folder, split):
    records = align(rows, read(folder / f"{split}.jsonl"))
    p = np.array([r["p"] for r in records])
    assert p.shape == (len(rows), 5)
    assert np.allclose(p.sum(1), 1) and np.all(p >= 0)
    assert np.array_equal(p.argmax(1), [r["pred"] for r in records])
    return p


def write_csv(path, records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    if path.exists() and path.read_text() != buf.getvalue():
        raise FileExistsError(path)
    path.write_text(buf.getvalue())


def audit(root):
    settings = json.loads((root / "settings.json").read_text())
    cfg = settings["config"]
    rows = read("data/train.jsonl")
    if settings["smoke"]:
        rows = rows[:19]
    result = {}
    history = []
    examples = {}
    for name in ("A", "B", "C"):
        records = read(root / name / "weights.jsonl")
        actual = {r["id"]: r["weight"] for r in records}
        assert len(records) == len(actual) == len(rows)
        expected = []
        for i, row in enumerate(rows):
            count = sum(h[i] for h in history)
            expected.append(1 + cfg["lambda"] * count / max(1, len(history)))
            if name == "C" and count not in examples:
                examples[count] = {
                    "id": row["id"],
                    "question": row["question"],
                    "choices": row["choices"],
                    "label": row["y"],
                    "weights": {},
                }
        norm = mean(expected)
        for row, weight in zip(rows, expected):
            assert abs(actual[row["id"]] - weight / norm) < 1e-6
        preds = align(rows, read(root / name / "train.jsonl"))
        wrong = [p["pred"] != r["y"] for p, r in zip(preds, rows)]
        result[name] = {
            "wrong": sum(wrong),
            "error": mean(wrong),
            "weights": Counter(actual.values()),
        }
        if history:
            prev = history[-1]
            result[name].update(
                fixed=sum(a and not b for a, b in zip(prev, wrong)),
                lost=sum(b and not a for a, b in zip(prev, wrong)),
                overlap=sum(a and b for a, b in zip(prev, wrong)),
            )
        history.append(wrong)
    for name in "ABC":
        by_id = {r["id"]: r for r in read(root / name / "weights.jsonl")}
        for row in examples.values():
            row["weights"][name] = by_id[row["id"]]["weight"]
    result["examples"] = examples
    print(json.dumps(result, indent=2))
    save(root / "audit.json", result)


def snapshot(root):
    settings = json.loads((root / "settings.json").read_text())
    if settings["smoke"] or settings["config"] != CFG:
        raise ValueError("Ayarlar veya koşu türü uyuşmuyor")
    files = [
        root / "dev/metrics.csv",
        *source_files(),
        Path("data/final.jsonl"),
        Path("configs/checksums.txt"),
    ]
    files.extend(
        root / name / "adapter/adapter_model.safetensors"
        for name in ("A", "B", "C", "long", "B0", "C0")
    )
    files.extend(
        root / name / "adapter/adapter_config.json" for name in ("A", "B", "C", "long", "B0", "C0")
    )
    return {
        "settings": settings,
        "primary": "E4 - E3",
        "methods": ["E0", "E1", "E2", "E3", "E4"],
        "hashes": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }
