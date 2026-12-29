"""E13 rank karşılaştırması ve E12 ile ortak ölçümler."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import f1_score

from lora.common import CFG, read, save
from lora.evaluation import compare, ensemble, load, probabilities, write_csv
from lora.studies.seeds import METHODS, SEEDS, check_training, locations, summarize
from lora.training import train_group

ROOT = Path("runs/E13")
RULES = ("equal", "vote")


def decisions(vectors):
    p = ensemble(vectors)
    votes = np.eye(5)[vectors.argmax(2)].sum(0)
    # E11 ile aynı eşitlik kuralı. Yalnız oy alan şıklar arasından seç.
    return p, {"equal": p.argmax(1), "vote": (votes + 0.1 * p).argmax(1)}


def evaluate(seed, method, rank, train, dev):
    folders = locations(seed, ROOT if rank == 16 else None)[method]
    check_training(seed, method, folders, train, rank=rank)
    return measure(seed, method, rank, folders, dev, None if rank == 8 else ROOT)


def measure(seed, method, rank, folders, dev, output):
    """E12 ve E13 için ortak geliştirme ölçümleri."""
    fits = [load(f / "training.json") for f in folders]
    for folder, fit in zip(folders, fits):
        adapter = load(folder / "adapter/adapter_config.json")
        assert adapter["r"] == rank and adapter["lora_alpha"] == 16
        assert not adapter["use_rslora"] and fit["trainable"] == 1089536 * rank // 8
    vectors = np.stack([probabilities(dev, f, "dev") for f in folders])
    gold = np.array([r["y"] for r in dev])
    p, pred = decisions(vectors)
    if output is None:
        ref = probabilities(dev, Path("runs/E10") / str(seed) / "comparison", method)
        np.testing.assert_allclose(p, ref)
    else:
        dest = output / str(seed) / "comparison"
        dest.mkdir(parents=True, exist_ok=True)
        save(
            dest / f"{method}.jsonl",
            [
                {
                    "id": r["id"],
                    "y": r["y"],
                    "choices": r["choices"],
                    "pred": int(pred["equal"][i]),
                    "vote": int(pred["vote"][i]),
                    "p": p[i].tolist(),
                }
                for i, r in enumerate(dev)
            ],
        )
    member_ok = vectors.argmax(2) == gold
    fit_s = sum(f["seconds"] for f in fits)
    rescore_s = sum(load(f / "train.json")["seconds"] for f in folders[:2]) if method != "E3" else 0
    metrics = []
    for rule, choice in pred.items():
        n = int(sum(choice == gold))
        metrics.append(
            {
                "seed": seed,
                "method": method,
                "rank": rank,
                "rule": rule,
                "correct": n,
                "wrong": len(dev) - n,
                "accuracy_pct": n / 10,
                "macro_f1": float(f1_score(gold, choice, average="macro")),
                "A": int(member_ok[0].sum()),
                "B": int(member_ok[1].sum()),
                "C": int(member_ok[2].sum()),
                "AB_equal": int(sum(vectors[:2].mean(0).argmax(1) == gold)),
                "all_wrong": int((~member_ok.any(0)).sum()),
                "fit_s": fit_s,
                "rescore_s": rescore_s,
                "total_s": fit_s + rescore_s,
                "peak_MiB": max(f["peak_MiB"] for f in fits),
                "ms_per_question": sum(load(f / "dev.json")["ms"] for f in folders),
            }
        )
    return metrics, pred


def report(seeds):
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    assert len(train) == 6000 and len(dev) == 1000 and len({r["id"] for r in train + dev}) == 7000
    gold = np.array([r["y"] for r in dev])
    with Path("runs/E11/metrics.csv").open() as f:
        reference = {
            (int(r["seed"]), r["method"], r["rule"]): int(r["correct"]) for r in csv.DictReader(f)
        }
    metrics, changes, contrasts = [], [], []
    for seed in seeds:
        right = {}
        for method in METHODS:
            for rank in (8, 16):
                rows, pred = evaluate(seed, method, rank, train, dev)
                metrics.extend(rows)
                for r in rows:
                    rule = r["rule"]
                    if rank == 8:
                        assert reference[seed, method, rule] == r["correct"]
                    right[rank, method, rule] = pred[rule] == gold
                print(seed, method, rank, [r["correct"] for r in rows])
            for rule in RULES:
                changes.append(
                    {
                        "seed": seed,
                        "method": method,
                        "rule": rule,
                        **compare(right[8, method, rule], right[16, method, rule]),
                    }
                )
        for rule in RULES:
            for method in ("E4", "E6"):
                contrasts.append(
                    {
                        "seed": seed,
                        "contrast": f"{method}-E3",
                        "rule": rule,
                        **compare(right[16, "E3", rule], right[16, method, rule]),
                    }
                )
    if seeds != SEEDS:
        return
    # Aynı soru farklı tohumlarda yeniden görülebilir.
    examples = []
    for seed in seeds:
        folder = ROOT / str(seed) / "comparison"
        for e3, e6, row in zip(
            read(folder / "E3.jsonl"), read(folder / "E6.jsonl"), dev, strict=True
        ):
            assert e3["id"] == e6["id"] == row["id"]
            y = row["y"]
            if (e3["pred"] == y) != (e6["pred"] == y):
                examples.append(
                    {
                        "seed": seed,
                        "id": row["id"],
                        "question": row["question"],
                        "correct": row["choices"][y],
                        "E3": row["choices"][e3["pred"]],
                        "E6": row["choices"][e6["pred"]],
                        "winner": "E3" if e3["pred"] == y else "E6",
                    }
                )
    if examples:
        write_csv(ROOT / "E3_E6_examples.csv", examples)
    summary = []
    for rule in RULES:
        for method in METHODS:
            for rank in (8, 16):
                group = [
                    r
                    for r in metrics
                    if (r["method"], r["rank"], r["rule"]) == (method, rank, rule)
                ]
                scores = [r["accuracy_pct"] for r in group]
                summary.append(
                    {
                        "method": method,
                        "rule": rule,
                        "rank": rank,
                        **summarize(scores),
                        **{
                            k: mean(r[k] for r in group)
                            for k in ("macro_f1", "total_s", "peak_MiB", "ms_per_question")
                        },
                    }
                )
    for name, records in (
        ("summary", summary),
        ("metrics", metrics),
        ("rank_changes", changes),
        ("contrasts", contrasts),
    ):
        write_csv(ROOT / f"{name}.csv", records)


def run():
    reference = json.loads(Path("runs/lambda1/settings.json").read_text())
    if CFG != reference["config"] or CFG["rank"] != 8 or CFG["alpha"] != 16:
        raise ValueError("Rank 8 referans ayarları gerekli")
    CFG["rank"] = 16
    for seed in (42, 52, 62):
        train_group(seed, output=Path("runs/E13"))
