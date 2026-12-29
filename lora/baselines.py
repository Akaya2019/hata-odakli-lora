"""Ek modellerin hazırlanması, eğitimi ve karşılaştırması."""

import json
import os
import time
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora import crossfit as e9_train
from lora import training as experiment
from lora.data import CFG, LETTERS, align, encode, read, save, verify
from lora.evaluation import compare, load, probabilities, write_csv
from lora.repeats import SEEDS
from lora.stacking import crossfit, folds
from lora.training import fit_member, fresh, run, score, train, train_group
from lora.variants import run_variant

BASE = Path.cwd()
MODELS = json.loads(Path("configs/models.json").read_text())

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


ROOT = Path("runs/models")
KEYS = ["reference", *MODELS]


def paths(key, stage, seed):
    runs = Path("runs") if key == "reference" else ROOT / key / "runs"
    base = runs / "lambda1" if seed == 42 else runs / "E10" / str(seed)
    alt = runs / "E6" if seed == 42 else base / "E6"
    if stage == "cpu":
        return {"E0": [ROOT / key / "cpu/base"]}
    if stage == "variants":
        return {m: [base / "A", runs / m / "B", runs / m / "C"] for m in ("E7", "E8")}
    if stage == "cross":
        aux = runs / "E9" / str(seed)
        return {"E9": [base / "A", aux / "B", aux / "C"]}
    if stage == "rank":
        base = runs / "E13" / str(seed)
        alt = base / "E6"
    if stage == "expanded":
        base = alt = runs / "E12" / str(seed)
    result = {
        "E3": [base / "A", base / "B0", base / "C0"],
        "E6": [base / "A", alt / "B", alt / "C"],
    }
    if stage != "expanded":
        result["E4"] = [base / "A", base / "B", base / "C"]
    if stage == "core" and seed == 42:
        result.update(E0=[base / "base"], E1=[base / "A"], E2=[base / "long"])
    return result


def combine_base(rows, y, keys, folder):
    """Eşit ağırlıkları beş katlı çapraz doğrulamayla seçilen ağırlıklarla karşılaştırır."""
    probs = {k: probabilities(rows, ROOT / k / "cpu/base", "dev") for k in keys}
    records = []
    for size in range(2, len(keys) + 1):
        for group in combinations(keys, size):
            p = np.mean([probs[k] for k in group], axis=0)
            pred = p.argmax(1)
            records.append(
                {
                    "models": "+".join(group),
                    "correct": int((pred == y).sum()),
                    "macro_f1": float(f1_score(y, pred, average="macro")),
                    "all_wrong": int(
                        np.all([probs[k].argmax(1) != y for k in group], axis=0).sum()
                    ),
                }
            )
    write_csv(folder / "base_combinations.csv", records)
    vectors = np.stack([probs[k] for k in keys], axis=1)
    results, learned, _ = crossfit(vectors, y, folds(y))
    write_csv(
        folder / "model_weights.csv",
        [
            {
                "fold": r["fold"],
                "rule": r["rule"],
                **{k: r[col] for k, col in zip(keys, "ABC", strict=True)},
            }
            for r in learned
        ],
    )
    write_csv(
        folder / "model_rules.csv",
        [
            {
                "rule": rule,
                "correct": int((pred == y).sum()),
                "macro_f1": float(f1_score(y, pred, average="macro")),
                **compare(probs["q4"].argmax(1) == y, pred == y),
            }
            for rule, pred in results.items()
        ],
    )
    pair = (probs["reference"] + probs["q4"]).argmax(1)
    write_csv(folder / "two_qwen.csv", [compare(probs["q4"].argmax(1) == y, pair == y)])


def report(stage, keys=KEYS):
    rows = read("data/dev.jsonl")
    y = np.array([r["y"] for r in rows])
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    folder = ROOT / "comparison" / stage
    folder.mkdir(parents=True, exist_ok=True)
    if stage == "cpu":
        combine_base(rows, y, keys, folder)
    metrics, pairs, weights = [], [], []
    seeds = (42,) if stage in ("variants", "cpu") else SEEDS
    for seed in seeds:
        right = {}
        for key in keys:
            for method, files in paths(key, stage, seed).items():
                p = np.stack([probabilities(rows, f, "dev") for f in files], axis=1)
                preds = {"equal": p.mean(1).argmax(1)}
                if len(files) == 3:
                    preds, learned, _ = crossfit(p, y, folds(y))
                    weights.extend(
                        {"key": key, "seed": "" if stage == "cpu" else seed, "method": method, **w}
                        for w in learned
                    )
                for rule, pred in preds.items():
                    ok = pred == y
                    right[key, method, rule] = ok
                    metrics.append(
                        {
                            "key": key,
                            "seed": "" if stage == "cpu" else seed,
                            "method": method,
                            "rule": rule,
                            "correct": int(ok.sum()),
                            "wrong": int((~ok).sum()),
                            "accuracy_pct": int(ok.sum()) / 10,
                            "macro_f1": float(f1_score(y, pred, average="macro")),
                            "all_wrong": int((p.argmax(2) != y[:, None]).all(1).sum()),
                        }
                    )
        for a, b in combinations(right, 2):
            if a[2] != b[2] or (a[0] != b[0] and a[1] != b[1]):
                continue
            pairs.append(
                {
                    "seed": "" if stage == "cpu" else seed,
                    "rule": a[2],
                    "from": "/".join(a[:2]),
                    "to": "/".join(b[:2]),
                    **compare(right[a], right[b]),
                }
            )
    summary = []
    for key, method, rule in sorted({(m["key"], m["method"], m["rule"]) for m in metrics}):
        group = [m for m in metrics if (m["key"], m["method"], m["rule"]) == (key, method, rule)]
        scores = [m["accuracy_pct"] for m in group]
        summary.append(
            {
                "key": key,
                "method": method,
                "rule": rule,
                "n": len(scores),
                "mean": mean(scores),
                "sd": stdev(scores) if len(scores) > 1 else "",
                "macro_f1": mean(r["macro_f1"] for r in group),
            }
        )
        if rule == "equal":
            print(key, method, scores)
    for name, records in (
        ("metrics", metrics),
        ("summary", summary),
        ("paired", pairs),
        ("weights", weights),
    ):
        if records:
            write_csv(folder / (name + ".csv"), records)
