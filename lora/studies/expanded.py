"""E12 genişletilmiş eğitim kümesi ve ayrı 740 soruluk değerlendirme."""

import hashlib
import json
import os
import random
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

from lora.common import CFG, read, save, source_files
from lora.data import convert, encode, key
from lora.evaluation import compare, load, probabilities, write_csv
from lora.studies.capacity import RULES, decisions, evaluate, measure
from lora.studies.seeds import SEEDS, check_training, summarize
from lora.training import fit_member

ROOT = Path("runs/E12")
METHODS = ("E3", "E6")


def verify_data():
    data = ROOT / "data"
    lock = load(ROOT / "split_lock.json")
    for name in ("train.jsonl", "dev.jsonl", "holdout.jsonl", "stats.json"):
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != lock[name]:
            raise ValueError(f"Bölüm değişti {name}")
    train, dev = read(data / "train.jsonl"), read(data / "dev.jsonl")
    old = read("data/train.jsonl")
    assert len(train) == 8000 and train[:6000] == old
    assert len(dev) == 1000 and dev == read("data/dev.jsonl")
    assert len({r["id"] for r in train + dev}) == 9000
    return old, train, dev


def members(seed, method):
    root = ROOT / str(seed)
    names = ("A", "B0", "C0") if method == "E3" else ("A", "B", "C")
    return tuple(root / name for name in names)


def report(seeds):
    old, train, dev = verify_data()
    gold = np.array([r["y"] for r in dev])
    metrics, changes = [], []
    for seed in seeds:
        right = {}
        for method in METHODS:
            folders = members(seed, method)
            check_training(seed, method, folders, train, expanded=True)
            for size, (rows, pred) in [
                (6000, evaluate(seed, method, 8, old, dev)),
                (8000, measure(seed, method, 8, folders, dev, ROOT)),
            ]:
                for r in rows:
                    metrics.append({"size": size, **r})
                    rule = r["rule"]
                    right[size, method, rule] = pred[rule] == gold
                print(seed, method, size, [r["correct"] for r in rows])
        for rule in RULES:
            for label, base, new in [
                ("E3 8000-6000", (6000, "E3"), (8000, "E3")),
                ("E6 8000-6000", (6000, "E6"), (8000, "E6")),
                ("6000 E6-E3", (6000, "E3"), (6000, "E6")),
                ("8000 E6-E3", (8000, "E3"), (8000, "E6")),
            ]:
                changes.append(
                    {
                        "seed": seed,
                        "rule": rule,
                        "contrast": label,
                        **compare(right[base + (rule,)], right[new + (rule,)]),
                    }
                )
    if seeds != SEEDS:
        return
    summary = []
    for rule in RULES:
        for method in METHODS:
            for size in (6000, 8000):
                group = [
                    r
                    for r in metrics
                    if (r["rule"], r["method"], r["size"]) == (rule, method, size)
                ]
                summary.append(
                    {
                        "rule": rule,
                        "method": method,
                        "size": size,
                        **summarize([r["accuracy_pct"] for r in group]),
                        **{
                            k: mean(r[k] for r in group)
                            for k in ("macro_f1", "total_s", "peak_MiB", "ms_per_question")
                        },
                    }
                )
    for name, records in (("metrics", metrics), ("changes", changes), ("summary", summary)):
        write_csv(ROOT / f"{name}.csv", records)


def prepare():
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    stats = json.loads(Path("data/stats.json").read_text())
    removed = {i for split, i in stats["removed"] if split == "train"}
    rows = [
        convert(r) for r in pq.read_table("raw/train.parquet").to_pylist() if r["id"] not in removed
    ]
    random.Random(CFG["split_seed"]).shuffle(rows)
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    if (len(rows), len(train), len(dev)) != (9740, 6000, 1000) or rows[:7000] != [
        {k: v for k, v in r.items() if k != "tokens"} for r in train + dev
    ]:
        raise ValueError("Eski bölümler yeniden üretilemedi")
    all_rows = rows + read("data/final.jsonl")
    for field in (key, lambda r: r["id"]):
        if len(set(map(field, all_rows))) != len(all_rows):
            raise ValueError("Yinelenen soru veya kimlik")
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True)
    for r in rows[7000:]:
        r["tokens"] = encode(tok, r, stats["candidates"])
    parts = {"train": train + rows[7000:9000], "dev": dev, "holdout": rows[9000:]}
    info = {k: stats[k] for k in ("config", "candidates", "pad", "removed")}
    info["config"]["train"] = 8000
    for name, part in parts.items():
        save(data / f"{name}.jsonl", part)
        info[name] = {"n": len(part)}
    save(data / "stats.json", info)
    save(
        ROOT / "split_lock.json",
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(data.glob("*.json*"))},
    )
    print("Bölümler sabitlendi", {k: len(v) for k, v in parts.items()})


def run():
    if CFG != json.loads(Path("runs/lambda1/settings.json").read_text())["config"]:
        raise ValueError("Referans ayarları değişmiş")
    prepare()
    # Ortak eğitim kodu model dosyalarını çalışma dizinindeki weights/ altında arar.
    link = ROOT / "weights"
    if not link.exists():
        link.symlink_to("../../weights", target_is_directory=True)
    if not link.samefile("weights"):
        raise ValueError("Temel model yolu farklı")
    os.chdir(ROOT)
    for seed in SEEDS:
        CFG.update({"seed": seed, "train": 8000, "lambda": 0.5})
        for name in ("A", "B0", "C0", "B", "C"):
            print("Grup", seed, name)
            fit_member(Path(str(seed)), name, rescore=name in ("A", "B"))


OUT = ROOT / "final"


def snapshot():
    verify_data()
    files = [
        Path(p)
        for p in (
            "configs/config.json",
            "configs/checksums.txt",
        )
    ]
    files.extend(source_files())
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

    from lora.studies.crossfit import base_model
    from lora.training import score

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


def final(mode):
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
