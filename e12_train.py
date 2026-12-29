"""E12 için veri bölümlerini sabitler ve E3 ile E6’yı eğitir."""

import hashlib
import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from common import CFG, read, save
from e10_train import fit_member
from prepare import convert, encode, key

ROOT = Path("runs/E12")
SEEDS = (42, 52, 62)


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


if __name__ == "__main__":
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
