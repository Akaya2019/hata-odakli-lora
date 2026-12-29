"""Ek modeller için veri hazırlığı, bellek denemesi ve eğitim."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora import training as experiment
from lora.common import CFG, LETTERS, align, read, save
from lora.data import encode, verify
from lora.evaluation import load
from lora.studies import crossfit as e9_train
from lora.studies.variants import run_variant
from lora.training import fit_member, fresh, run, score, train, train_group

BASE = Path.cwd()
MODELS = json.loads(Path("configs/models.json").read_text())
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
        raise RuntimeError("BF16 CUDA gerekli. Önce bellek denemesi ile kontrol et.")
    if not (BASE / "runs/models" / key / "probe_16/check.json").exists():
        raise RuntimeError("Önce en uzun sorularda bellek denetimi yap.")
    # Her iki eğitim yolu da aktivasyonları geri yayılımda yeniden hesaplar.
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


@torch.inference_mode()
def evaluate(key):
    root = Path("runs/models") / key
    out = root / "cpu/base"
    out.mkdir(exist_ok=True, parents=True)
    if (out / "dev.json").exists():
        return
    source = Path(".") if key == "reference" else root
    info = load(source / "data/stats.json")
    rows = read(source / "data/dev.jsonl")
    assert len(rows) == 1000
    experiment.DEVICE = "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        source / "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    preds = []
    seconds = 0
    for start in range(0, len(rows), 40):
        block = out / f"part_{start}.json"
        if not block.exists():
            t = time.perf_counter()
            records = []
            for i in range(start, start + 40, 8):
                batch = rows[i : i + 8]
                probs = experiment.last_logits(model, batch, info).softmax(-1)
                assert torch.isfinite(probs).all()
                for row, p in zip(batch, probs):
                    records.append(
                        {
                            "id": row["id"],
                            "choices": row["choices"],
                            "y": row["y"],
                            "pred": int(p.argmax()),
                            "p": p.tolist(),
                        }
                    )
            save(block, {"seconds": time.perf_counter() - t, "records": records})
        result = load(block)
        preds.extend(result["records"])
        seconds += result["seconds"]
        print(key, len(preds), round(seconds, 2))
    save(out / "dev.jsonl", align(rows, preds))
    save(
        out / "dev.json",
        {
            "seconds": seconds,
            "correct": sum(r["pred"] == r["y"] for r in preds),
            "device": "cpu",
            "batch": 8,
            "dtype": "bf16",
        },
    )


@torch.inference_mode()
def check(key):
    path = Path("runs/models") / key
    model = AutoModelForCausalLM.from_pretrained(
        path / "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    info = load(path / "data/stats.json")
    rows = read(path / "data/dev.jsonl")
    experiment.DEVICE = "cpu"
    t = time.perf_counter()
    score = experiment.last_logits(model, rows[:2], info)
    ids = torch.tensor([rows[0]["tokens"]])
    full = (
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
        .logits[0, -1, info["candidates"]]
        .float()
    )
    single = experiment.last_logits(model, rows[:1], info)[0]
    print(key, "süre", time.perf_counter() - t, "en büyük fark", (single - full).abs().max().item())
    torch.testing.assert_close(single, full, rtol=0.01, atol=0.125)
    assert torch.isfinite(score).all() and full.argmax() == single.argmax()


def probe(key, micro=4):
    folder = Path("runs/models") / key
    CFG.update(load(folder / "config.json"))
    CFG.update(micro=micro, accum=16 // micro)
    info = load(folder / "data/stats.json")
    rows = sorted(read(folder / "data/train.jsonl"), key=lambda r: -len(r["tokens"]))[:16]
    out = folder / ("probe" if micro == 4 else f"probe_{micro}")
    out.mkdir(exist_ok=True)
    if (out / "check.json").exists():
        print(key, load(out / "training.json"), load(out / "check.json"))
        return
    from transformers import AutoModelForCausalLM

    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        folder / "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model = fresh(base, CFG["seed"], checkpointing=True)
    train(model, out, rows, np.ones(16), info, CFG["seed"], 1)
    assert any(p.detach().count_nonzero() for n, p in model.named_parameters() if "lora_B" in n)
    score(model, out, rows, info, "check")
    print(key, load(out / "training.json"), load(out / "check.json"))
