"""E12 için önceden sabitlenen değerlendirme. Yeni eğitim veya ayar seçimi yapmaz."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import read, save
from compare_dev import probabilities, write_csv
from e12_report import METHODS, ROOT, SEEDS, members, verify_data
from e13_report import RULES, decisions
from report import compare, load

OUT = ROOT / "final"


def snapshot():
    verify_data()
    files = [
        Path(p)
        for p in (
            "config.json",
            "checksums.txt",
            "common.py",
            "experiment.py",
            "e9_train.py",
            "report.py",
            "e12_final.py",
            "e12_report.py",
            "e13_report.py",
            "compare_dev.py",
        )
    ]
    files.extend([ROOT / "split_lock.json", ROOT / "summary.csv"])
    for seed in SEEDS:
        files.append(ROOT / str(seed) / "settings.json")
        for method in METHODS:
            for f in members(seed, method):
                files.extend(
                    [f / "adapter/adapter_config.json", f / "adapter/adapter_model.safetensors"]
                )
    return {
        "primary": "E6 - E3 equal",
        "secondary": "E6 - E3 vote",
        "seeds": list(SEEDS),
        "n": 740,
        "interval": "paired question bootstrap, mean of three seeds, percentile 95%, 20000, RNG 42",
        "hashes": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in set(files)},
    }


def infer(rows):
    from peft import PeftModel

    from e9_train import base_model
    from experiment import score

    info = load(ROOT / "data/stats.json")
    for seed in SEEDS:
        for method in METHODS:
            for folder in members(seed, method):
                dest = OUT / str(seed) / folder.name
                dest.mkdir(parents=True, exist_ok=True)
                if not (dest / "holdout.json").exists():
                    print(dest)
                    model = PeftModel.from_pretrained(base_model(), folder / "adapter")
                    score(model, dest, rows, info, "holdout")
                    del model


def analyze(rows):
    gold = np.array([r["y"] for r in rows])
    metrics, paired = [], []
    differences = {rule: [] for rule in RULES}
    for seed in SEEDS:
        right = {}
        for method in METHODS:
            folders = [OUT / str(seed) / f.name for f in members(seed, method)]
            v = np.stack([probabilities(rows, f, "holdout") for f in folders])
            p, pred = decisions(v)
            save(
                OUT / str(seed) / f"{method}.jsonl",
                [
                    dict(
                        id=r["id"],
                        choices=r["choices"],
                        y=r["y"],
                        p=p[i].tolist(),
                        pred=int(pred["equal"][i]),
                        vote=int(pred["vote"][i]),
                    )
                    for i, r in enumerate(rows)
                ],
            )
            for rule in RULES:
                ok = pred[rule] == gold
                right[method, rule] = ok
                metrics.append(
                    dict(
                        seed=seed,
                        method=method,
                        rule=rule,
                        correct=int(ok.sum()),
                        wrong=int((~ok).sum()),
                        accuracy=100 * ok.mean(),
                        macro_f1=f1_score(gold, pred[rule], average="macro"),
                        A=int(sum(v[0].argmax(1) == gold)),
                        B=int(sum(v[1].argmax(1) == gold)),
                        C=int(sum(v[2].argmax(1) == gold)),
                        AB=int(sum(v[:2].mean(0).argmax(1) == gold)),
                        all_wrong=int((v.argmax(2) != gold).all(0).sum()),
                        ms=sum(load(f / "holdout.json")["ms"] for f in folders),
                    )
                )
        for rule in RULES:
            a, b = right["E3", rule], right["E6", rule]
            paired.append(dict(seed=seed, rule=rule, **compare(a, b)))
            differences[rule].append(b.astype(int) - a.astype(int))
    intervals = []
    for rule in RULES:
        d = np.mean(differences[rule], axis=0) * 100
        rng = np.random.default_rng(42)
        draws = rng.choice(d, size=(20000, len(d))).mean(1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        intervals.append(dict(rule=rule, pp=d.mean(), low=lo, high=hi))
    for name, data in (("metrics", metrics), ("paired", paired), ("intervals", intervals)):
        write_csv(OUT / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "score", "report"])
    mode = parser.parse_args().mode
    OUT.mkdir(exist_ok=True)
    lock = OUT / "protocol.json"
    if mode == "freeze":
        if not lock.exists():
            save(lock, snapshot())
    if load(lock) != snapshot():
        raise ValueError("Sabitlenen deney değişmiş")
    if mode != "freeze":
        rows = read(ROOT / "data/holdout.jsonl")
        assert len(rows) == 740
        if mode == "score":
            infer(rows)
        analyze(rows)
