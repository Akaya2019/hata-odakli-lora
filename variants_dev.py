"""E6–E8 için A’yı sabit tutup B ve C’yi yeniden eğitir."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import CFG, align, read, save

SOURCE = Path("runs/lambda1")
STRENGTH = {"E6": 0.5, "E7": 1.0, "E8": 1.0}


def error_score(record, method):
    y, pred, p = record["y"], record["pred"], record["p"]
    if pred == y:
        return 0.0
    if method == "E6":
        return 1.0
    if method == "E7":
        higher = sum(value > p[y] for value in p)
        return 1.0 if higher == 1 else 0.25
    if method == "E8":
        return 1.0 - (p[pred] - p[y])
    raise ValueError(method)


def prepare_weights(root, name, method, rows):
    from experiment import weights

    history = [SOURCE / "A"]
    if name == "C":
        history.append(root / "B")
    scores = []
    for folder in history:
        preds = align(rows, read(folder / "train.jsonl"))
        scores.append([error_score(p, method) for p in preds])
    rate, w = weights(len(rows), scores, STRENGTH[method])
    assert np.isclose(w.mean(), 1) and (w > 0).all()
    save(
        root / name / "weights.jsonl",
        [{"id": r["id"], "rate": s, "weight": v} for r, s, v in zip(rows, rate, w)],
    )
    return w


def fit(root, name, method, rows, info):
    import torch
    from transformers import AutoModelForCausalLM

    from experiment import fresh, train

    folder = root / name
    folder.mkdir(exist_ok=True)
    w = prepare_weights(root, name, method, rows)
    if (folder / "training.json").exists():
        return
    assert torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    seed = CFG["seed"] + (1 if name == "B" else 2)
    train(fresh(base, seed), folder, rows, w, info, seed, 1)


def run_variant(method):
    from experiment import run

    root = Path("runs") / method
    root.mkdir(exist_ok=True)
    settings = json.loads((SOURCE / "settings.json").read_text())
    if settings["config"] != CFG or settings["smoke"]:
        raise ValueError("config.json ile ortak koşu uyumsuz")
    CFG.update(method=method, **{"lambda": STRENGTH[method]})
    save(root / "settings.json", {**settings, "config": CFG})
    save(root / "shared.json", {"source": str(SOURCE), "shared": ["A", "B0", "C0"]})
    info = json.loads(Path("data/stats.json").read_text())
    rows = read("data/train.jsonl")
    assert len(rows) == CFG["train"] and len({r["id"] for r in rows}) == len(rows)
    for name in ("B", "C"):
        fit(root, name, method, rows, info)
        for split in ("train", "dev"):
            run(root, name, split, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=STRENGTH)
    run_variant(parser.parse_args().method)
