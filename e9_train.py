"""İç içe çapraz tahmin. Yardımcı adaptörler yalnız eğitim verisini görür."""

import argparse
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM

from common import CFG, align, read, save
from e10_report import SEEDS, locations
from experiment import fresh, score, train, weights
from report import load

ROOT = Path("runs/E9")
FOLDS = (0, 1, 2)


def split_folds(rows):
    labels = [r["y"] for r in rows]
    splitter = StratifiedKFold(3, shuffle=True, random_state=CFG["split_seed"])
    folds = np.empty(len(rows), dtype=int)
    for k, (_, held) in enumerate(splitter.split(rows, labels)):
        folds[held] = k
    return folds


def select(rows, folds, mask):
    return [r for r, k in zip(rows, folds) if k in mask]


def errors(rows, predictions):
    return [r["pred"] != r["y"] for r in align(rows, predictions)]


def base_model():
    return AutoModelForCausalLM.from_pretrained(
        "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")


def fit_score(folder, rows, history, seed, targets, info):
    folder.mkdir(exist_ok=True, parents=True)
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) >= 2000
    assert all(ids.isdisjoint(r["id"] for r in part) for part in targets.values())
    rate, w = weights(len(rows), history, CFG["lambda"])
    save(
        folder / "weights.jsonl",
        [{"id": r["id"], "rate": a, "weight": v} for r, a, v in zip(rows, rate, w)],
    )
    if not (folder / "training.json").exists():
        torch.cuda.reset_peak_memory_stats()
        train(fresh(base_model(), seed), folder, rows, w, info, seed, 1)
    missing = [k for k in targets if not (folder / f"{k}.json").exists()]
    if missing:
        model = PeftModel.from_pretrained(base_model(), folder / "adapter")
        for k in missing:
            score(model, folder, targets[k], info, k)


def inner_predictions(root, held):
    # Dış kat hariç iki parça birbirini puanlar. Her parça yalnız kendisiyle eğitilir.
    other = [k for k in FOLDS if k != held]
    i, j = other
    return read(root / f"inner_{i}" / f"fold_{j}.jsonl") + read(
        root / f"inner_{j}" / f"fold_{i}.jsonl"
    )


def run_seed(seed, rows, dev, folds, info):
    root = ROOT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    shared = locations(seed)["E4"][0]
    reference = load(shared.parent / "settings.json")
    assert reference["config"] == {**CFG, "seed": seed} and not reference["smoke"]
    save(
        root / "settings.json",
        {
            **reference,
            "shared_A": str(shared),
            "fold_seed": CFG["split_seed"],
            "outer_folds": 3,
            "inner_folds": 2,
        },
    )
    partitions = [select(rows, folds, [i]) for i in FOLDS]
    for member in ("A", "B"):
        if member == "B":
            # Üç iç A modeli, altı yönlü iç tahmin için tekrar kullanılır.
            for i in FOLDS:
                targets = {f"fold_{j}": partitions[j] for j in FOLDS if j != i}
                fit_score(root / f"inner_{i}", partitions[i], [], seed, targets, info)
        oof = []
        for k in FOLDS:
            subset = select(rows, folds, set(FOLDS) - {k})
            history = [] if member == "A" else [errors(subset, inner_predictions(root, k))]
            folder = root / f"{member}_{k}"
            fit_score(
                folder, subset, history, seed + int(member == "B"), {"held": partitions[k]}, info
            )
            oof.extend(align(partitions[k], read(folder / "held.jsonl")))
        save(root / f"{member}_oof.jsonl", align(rows, oof))
        full_history = [errors(rows, read(root / "A_oof.jsonl"))]
        if member == "B":
            full_history.append(errors(rows, oof))
        target = "B" if member == "A" else "C"
        fit_score(root / target, rows, full_history, seed + len(full_history), {"dev": dev}, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    assert torch.cuda.is_bf16_supported() and CFG["lambda"] == 1
    info = load(Path("data/stats.json"))
    assert all(CFG[k] == v for k, v in info["config"].items())
    rows, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    assert len(rows) == 6000 and len(dev) == 1000 and len({r["id"] for r in rows + dev}) == 7000
    folds = split_folds(rows)
    ROOT.mkdir(exist_ok=True)
    save(ROOT / "folds.jsonl", [{"id": r["id"], "fold": int(k)} for r, k in zip(rows, folds)])
    for seed in [args.seed] if args.seed else SEEDS:
        run_seed(seed, rows, dev, folds, info)
