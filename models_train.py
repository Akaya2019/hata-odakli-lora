"""Farklı modelleri aynı veri bölümlerinde eğitir."""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer

import e9_train
import experiment
from common import CFG, LETTERS, read, save
from e10_train import fit_member, train_group
from experiment import run
from models_fetch import verify
from models_probe import new_adapter
from prepare import encode
from variants_dev import run_variant

BASE = Path.cwd()
MODELS = json.loads(Path("models.json").read_text())
SEEDS = (42, 52, 62)
DEFAULT = CFG.copy()
verified = set()


def prepare_data(work, cfg, expanded=False):
    source = BASE / ("runs/E12/data" if expanded else "data")
    dest = work / "data"
    dest.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(work / "weights", local_files_only=True)
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    assert len(set(ids)) == 5
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Mistral, [/INST] ile yanıt arasında bir boşluk bekler.
    prefix = " " if cfg["model"].startswith("mistralai/") else ""
    chat = [{"role": "user", "content": "Example"}]
    before = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    after = tok.apply_chat_template(chat + [{"role": "assistant", "content": "A"}], tokenize=False)
    assert after.startswith(before + prefix + "A")
    info = {
        "answer_prefix": prefix,
        "config": {k: cfg[k] for k in ("revision", "data_revision", "split_seed", "train", "dev")},
        "candidates": ids,
        "pad": tok.pad_token_id,
    }
    seen = set()
    for split in ("train", "dev"):
        rows = read(source / f"{split}.jsonl")
        for r in rows:
            assert r["id"] not in seen
            seen.add(r["id"])
            r["tokens"] = encode(tok, r, ids, prefix)
        assert len(rows) == cfg[split]
        info[split] = {"n": len(rows), "max": max(len(r["tokens"]) for r in rows)}
        save(dest / f"{split}.jsonl", rows)
    save(dest / "stats.json", info)
    print(work, info)


def start(key, expanded):
    spec = MODELS[key]
    root = BASE / "runs/models" / key
    if key not in verified:
        verify(root / "weights", spec)
        verified.add(key)
    cfg = dict(DEFAULT, model=spec["model"], revision=spec["revision"])
    cfg.update(micro=4, accum=4, eval_batch=8)
    if expanded:
        root = root / "runs/E12"
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "weights").exists():
            (root / "weights").symlink_to("../../weights", target_is_directory=True)
        cfg.update({"train": 8000, "lambda": 0.5})
    save(root / "config.json", cfg)
    prepare_data(root, cfg, expanded)
    os.chdir(root)
    CFG.clear()
    CFG.update(cfg)
    return cfg


def execute(key, stage, seeds=SEEDS):
    cfg = start(key, stage == "expanded")
    if stage == "prepare":
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA gerekli. Önce models_probe.py ile kontrol et.")
    if not (BASE / "runs/models" / key / "probe_16/check.json").exists():
        raise RuntimeError("Önce models_probe.py ile en uzun sorularda bellek denetimi yap.")
    # Her iki eğitim yolu da aktivasyonları geri yayılımda yeniden hesaplar.
    experiment.fresh = e9_train.fresh = new_adapter
    cfg.update(micro=16, accum=1, gradient_checkpointing=True)
    save("gpu_config.json", cfg)
    for seed in seeds:
        print(key, stage, seed)
        CFG.clear()
        CFG.update(cfg, seed=seed)
        if stage == "core":
            if seed == 42:
                folder = Path("runs/lambda1")
                run(folder, "base", "dev", False)
                for name in ("A", "B0", "C0", "B", "C", "long"):
                    fit_member(folder, name, rescore=name in ("A", "B"))
                run_variant("E6")
            else:
                train_group(seed)
        elif stage == "variants":
            for method in ("E7", "E8"):
                CFG.clear()
                CFG.update(cfg)
                run_variant(method)
            break
        elif stage == "cross":
            CFG.update(cfg)
            rows, dev = read("data/train.jsonl"), read("data/dev.jsonl")
            folds = e9_train.split_folds(rows)
            e9_train.ROOT.mkdir(exist_ok=True)
            save(
                e9_train.ROOT / "folds.jsonl",
                [{"id": r["id"], "fold": int(k)} for r, k in zip(rows, folds)],
            )
            e9_train.run_seed(
                seed, rows, dev, folds, json.loads(Path("data/stats.json").read_text())
            )
        elif stage == "rank":
            CFG["rank"] = 16
            train_group(seed, Path("runs/E13"))
        elif stage == "expanded":
            for name in ("A", "B0", "C0", "B", "C"):
                fit_member(Path(str(seed)), name, rescore=name in ("A", "B"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    stages = ["core", "variants", "cross", "rank", "expanded"]
    parser.add_argument("--stages", nargs="+", choices=["prepare", *stages], default=stages)
    args = parser.parse_args()
    for stage in args.stages:
        for key in args.models:
            execute(key, stage, args.seeds)
