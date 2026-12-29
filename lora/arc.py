"""ARC-Easy veri hazırlığı, üç tohum grubu ve test ölçümleri."""

import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora.common import CFG, align, read, save, source_files
from lora.data import fetch, key
from lora.training import fresh, last_logits, loss, run, train_group, weights

REV = "210d026faf9955653af8916fad021475a3f00453"
ROOT = Path("runs/arc")
LETTERS = "ABCD"


def encode(tok, r, candidates):
    options = "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, r["choices"]))
    prompt = "Answer with only the letter A, B, C or D.\n" + r["question"] + "\n" + options
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    ids = tok.encode(prefix, add_special_tokens=False)
    for c, token in zip(LETTERS, candidates):
        assert tok.encode(prefix + c, add_special_tokens=False) == ids + [token]
    return ids


def prepare():
    for split in ("train", "validation", "test"):
        fetch(
            "datasets/allenai/ai2_arc",
            REV,
            f"ARC-Easy/{split}-00000-of-00001.parquet",
            f"raw/arc/{split}.parquet",
        )
    subprocess.run(["sha256sum", "-c", "configs/arc.sha256"], check=True)
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True)
    candidates = [tok.convert_tokens_to_ids(c) for c in LETTERS]
    stats = dict(
        candidates=candidates,
        pad=tok.pad_token_id,
        removed=[],
        config=dict(dataset="allenai/ai2_arc/ARC-Easy", data_revision=REV),
    )
    seen, ids = set(), set()
    for src, split in (("test", "test"), ("validation", "dev"), ("train", "train")):
        rows = []
        for r in pq.read_table(f"raw/arc/{src}.parquet").to_pylist():
            labels = r["choices"]["label"]
            if len(labels) != 4 or key(r) in seen or r["id"] in ids:
                stats["removed"].append(
                    [src, r["id"], "options" if len(labels) != 4 else "duplicate"]
                )
                continue
            assert "".join(labels) in ("ABCD", "1234") and len(r["choices"]["text"]) == 4
            seen.add(key(r))
            ids.add(r["id"])
            row = dict(
                id=r["id"],
                question=r["question"],
                choices=r["choices"]["text"],
                y=labels.index(r["answerKey"]),
            )
            row["tokens"] = encode(tok, row, candidates)
            rows.append(row)
        assert len(rows) >= (2000 if split == "train" else 500)
        stats[split] = dict(
            n=len(rows),
            labels=Counter(r["y"] for r in rows),
            max_tokens=max(len(r["tokens"]) for r in rows),
        )
        print(split, stats[split])
        save(data / f"{split}.jsonl", rows)
    save(data / "stats.json", stats)


SEEDS = (42, 52, 62)
MEMBERS = ("A", "B0", "C0", "B", "C", "E6/B", "E6/C")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_all():
    info = json.loads((ROOT / "data/stats.json").read_text())
    CFG.update(info["config"], train=info["train"]["n"], dev=info["dev"]["n"])
    protocol = dict(
        config=CFG.copy(),
        seeds=SEEDS,
        primary="E4-E3",
        secondary="E6-E3",
        rule="mean probabilities",
        test=info["test"]["n"],
        hashes={
            str(p): digest(p)
            for p in list((ROOT / "data").glob("*"))
            + source_files()
            + [
                Path("configs/config.json"),
                Path("configs/arc.sha256"),
                Path("configs/checksums.txt"),
            ]
        },
    )
    save(ROOT / "protocol.json", protocol)
    # Ortak deney kodunun göreli data/ ve weights/ yollarını izole et.
    weights = ROOT / "weights"
    if not weights.exists():
        weights.symlink_to("../../weights", target_is_directory=True)
    assert weights.resolve() == Path("weights").resolve()
    os.chdir(ROOT)
    print(torch.cuda.get_device_name(), flush=True)
    run(Path("reference"), "base", "dev", False)
    for seed in SEEDS:
        train_group(seed, Path("."))
    folders = [Path(str(s)) / m for s in SEEDS for m in MEMBERS]
    frozen = {}
    for folder in folders:
        assert (folder / "dev.json").exists()
        for name in (
            "adapter/adapter_model.safetensors",
            "adapter/adapter_config.json",
            "training.json",
            "dev.jsonl",
        ):
            frozen[str(folder / name)] = digest(folder / name)
    save("frozen.json", frozen)
    # Test yalnız bütün adaptörler sabitlendikten sonra çalışır.
    for root, name in [(Path("reference"), "base")] + [(p.parent, p.name) for p in folders]:
        CFG.update(json.loads((root / "settings.json").read_text())["config"])
        print("test", root, name, flush=True)
        run(root, name, "test", False)


GROUPS = {"E1": ["A"], "E3": ["A", "B0", "C0"], "E4": ["A", "B", "C"], "E6": ["A", "E6/B", "E6/C"]}


def meta(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit():
    rows = read(ROOT / "data/train.jsonl")
    for seed in SEEDS:
        folder = ROOT / str(seed)

        def misses(name):
            preds = align(rows, read(folder / name / "train.jsonl"))
            return np.array([p["pred"] != p["y"] for p in preds], float)

        a = misses("A")
        for name in MEMBERS:
            run = folder / name
            role = run.name[0]
            train = meta(run / "training.json")
            assert train["steps"] == (len(rows) + 15) // 16
            assert train["seed"] == seed + "ABC".index(role)
            w = read(run / "weights.jsonl")
            assert [r["id"] for r in rows] == [r["id"] for r in w]
            expected = np.ones(len(rows))
            if name not in ("A", "B0", "C0"):
                rate = a if role == "B" else (a + misses(name[:-1] + "B")) / 2
                expected += (0.5 if name.startswith("E6") else 1) * rate
            np.testing.assert_allclose([r["weight"] for r in w], expected / expected.mean())


def interval(d):
    # Aynı sorunun üç tekrarı tek örnek sayılır.
    values, counts = np.unique(d.sum(axis=0), return_counts=True)
    samples = np.random.default_rng(42).multinomial(d.shape[1], counts / counts.sum(), 20000)
    return np.percentile(samples @ values * 100 / d.size, [2.5, 97.5])


def report(split):
    rows = read(ROOT / "data" / (split + ".jsonl"))
    n = len(rows)
    gold = np.array([r["y"] for r in rows])
    out = ROOT / ("results_" + split)
    out.mkdir(exist_ok=True)
    metrics, scores = [], {}

    def measure(seed, method, members):
        probs = []
        for path in members:
            pred = align(rows, read(path / (split + ".jsonl")))
            p = np.array([r["p"] for r in pred])
            assert p.shape == (n, 4) and np.isfinite(p).all() and p.min() >= 0
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert np.array_equal(p.argmax(1), [r["pred"] for r in pred])
            probs.append(p)
        mean = np.mean(probs, axis=0)
        y = mean.argmax(1)
        save(
            out / f"{seed}_{method}.jsonl",
            [
                dict(id=r["id"], y=r["y"], pred=int(v), p=p.tolist())
                for r, v, p in zip(rows, y, mean)
            ],
        )
        ok = (y == gold).astype(int)
        scores.setdefault(method, []).append(ok)
        fit = [meta(m / "training.json") for m in members if method != "E0"]
        extra = (
            sum(meta(m / "train.json")["seconds"] for m in members[:2])
            if method in ("E4", "E6")
            else 0
        )
        infer = [meta(m / f"{split}.json") for m in members]
        metrics.append(
            dict(
                seed=seed,
                method=method,
                n=n,
                correct=ok.sum(),
                wrong=n - ok.sum(),
                accuracy=100 * ok.mean(),
                macro_f1=f1_score(gold, y, average="macro"),
                fit_s=sum(x["seconds"] for x in fit),
                rescore_s=extra,
                peak_MiB=max(x["peak_MiB"] for x in fit + infer),
                ms_per_question=sum(x["ms"] for x in infer),
            )
        )

    measure("base", "E0", [ROOT / "reference/base"])
    for seed in SEEDS:
        for method, names in GROUPS.items():
            measure(seed, method, [ROOT / str(seed) / name for name in names])
    write(out / "metrics.csv", metrics)
    summary = []
    for method, items in scores.items():
        x = np.mean(items, axis=1) * 100
        group = [m for m in metrics if m["method"] == method]
        summary.append(
            dict(
                method=method,
                mean_pct=x.mean(),
                sd_pp=x.std(ddof=1) if len(x) > 1 else "",
                macro_f1=np.mean([m["macro_f1"] for m in group]),
                train_s=np.mean([m["fit_s"] + m["rescore_s"] for m in group]),
                ms=np.mean([m["ms_per_question"] for m in group]),
            )
        )
        print(split, method, np.sum(items, axis=1), round(x.mean(), 3))
    write(out / "summary.csv", summary)
    pairs = []
    for ref in ("E0", "E1", "E3"):
        for method in ("E1", "E3", "E4", "E6"):
            if method <= ref:
                continue
            d = np.array(scores[method]) - np.array(scores[ref])
            low, high = interval(d)
            pairs.append(
                dict(
                    pair=method + "-" + ref,
                    delta_pp=100 * d.mean(),
                    low=low,
                    high=high,
                    gained=(d > 0).sum() / 3,
                    lost=(d < 0).sum() / 3,
                )
            )
    write(out / "paired.csv", pairs)


def smoke():
    data = Path("runs/arc/data")
    info = json.loads((data / "stats.json").read_text())
    parts = [read(data / f"{s}.jsonl") for s in ("train", "dev", "test")]
    rows = sum(parts, [])
    assert len(rows) == len(set(map(key, rows))) == len({r["id"] for r in rows})
    assert all(len(r["choices"]) == 4 and 0 <= r["y"] < 4 for r in rows)
    sample = parts[0][:16]
    labels = torch.tensor([r["y"] for r in sample])
    errors = []
    for seed in (42, 43):
        base = AutoModelForCausalLM.from_pretrained(
            "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        model = fresh(base, seed)
        model.train()
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0
        )
        _, w = weights(len(sample), errors, 1)
        print(seed, "weights", sorted(set(w)), flush=True)
        if errors:
            assert len(set(w)) == 2 and abs(w.mean() - 1) < 1e-6
        logits = last_logits(model, sample, info)
        assert logits.shape == (16, 4)
        obj = loss(logits, labels, torch.tensor(w, dtype=torch.float32), len(sample))
        assert torch.isfinite(obj)
        obj.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = last_logits(model, sample, info).argmax(1)
            errors.append((pred != labels).tolist())
            print("loss", obj.item(), "errors", sum(errors[-1]), flush=True)
        del base, model, opt, obj, logits
    print("OK")


def summarize():
    audit()
    report("dev")
    report("test")
