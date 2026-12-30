"""Qwen3.5 eğitimi, tohum tekrarları ve model karşılaştırması."""

import csv
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import f1_score
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from lora.data import CFG, LETTERS, align, encode, read, save, verify
from lora.data import key as question_key
from lora.evaluation import compare, load, probabilities, write_csv
from lora.repeats import decisions
from lora.training import PLAN, fresh, last_logits, score, train, weights

SPECS = json.loads(Path("configs/q35.json").read_text())


def prepare(root):
    tok = AutoTokenizer.from_pretrained(root / "weights", local_files_only=True)
    candidates = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    assert len(set(candidates)) == 5 and tok.pad_token_id is not None
    msg = [{"role": "user", "content": "Example"}]
    prefix = tok.apply_chat_template(
        msg, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    for c in LETTERS:
        answer = tok.apply_chat_template(
            msg + [{"role": "assistant", "content": c}], enable_thinking=False, tokenize=False
        )
        assert answer.startswith(prefix + c)
    info = {"candidates": candidates, "pad": tok.pad_token_id, "enable_thinking": False}
    data = root / "data"
    data.mkdir(exist_ok=True)
    parts = {}
    seen = set()
    for split in ("train", "dev"):
        rows = read(f"data/{split}.jsonl")
        assert len(rows) == CFG[split]
        for r in rows:
            assert r["id"] not in seen
            seen.add(r["id"])
            r["tokens"] = encode(tok, r, candidates, enable_thinking=False)
        info[split] = {"n": len(rows), "max": max(len(r["tokens"]) for r in rows)}
        save(data / f"{split}.jsonl", rows)
        parts[split] = rows
    save(data / "stats.json", info)
    print(info)
    return parts, info


def load_base(root):
    path = root / "weights"
    cfg = AutoConfig.from_pretrained(path, local_files_only=True).text_config
    opts = {}
    if CFG["nf4"]:
        opts["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model, diagnostics = AutoModelForCausalLM.from_pretrained(
        path,
        config=cfg,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        output_loading_info=True,
        **opts,
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if diagnostics.get(field):
            raise ValueError(str(diagnostics[field])[:500])
    assert bool(getattr(model, "is_loaded_in_4bit", False)) == CFG["nf4"]
    model.requires_grad_(False)
    assert all(p.device.type == "cuda" for p in model.parameters())
    count = cfg.layer_types.count("full_attention")
    for name in CFG["targets"]:
        assert sum(k.endswith("." + name) for k, _ in model.named_modules()) == count
    return model


@torch.no_grad()
def validate(model, row, info):
    model.eval()
    ids = torch.tensor([row["tokens"]], device="cuda")
    full = model(
        input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1
    ).logits
    ref = full[0, -1, info["candidates"]].float()
    fast = last_logits(model, [row], info)[0]
    torch.testing.assert_close(fast, ref, rtol=0.01, atol=0.125)
    assert ref.argmax() == fast.argmax()
    return float((ref - fast).abs().max())


def probe(root, rows, info):
    out = root / f"probe_{CFG['micro']}"
    out.mkdir(exist_ok=True)
    if (out / "ok.json").exists():
        return
    torch.cuda.reset_peak_memory_stats()
    base = load_base(root)
    subset = sorted(rows, key=lambda r: -len(r["tokens"]))[:16]
    diff = validate(base, subset[0], info)
    model = fresh(base, 42, checkpointing=True)
    train(model, out, subset, np.ones(16), info, 42, 1)
    changed = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert (
        changed
        and all(torch.isfinite(p).all() for p in changed)
        and any(p.count_nonzero() for p in changed)
    )
    score(model, out, subset, info, "check")
    save(out / "ok.json", {"max_logit_diff": diff, "targets": len(changed)})
    print("PROBE", root, (out / "training.json").read_text())


def member(root, folder, name, parts, info, strength):
    folder.mkdir(exist_ok=True, parents=True)
    needs_train = name in ("A", "B")
    todo = ["dev"] + (["train"] if needs_train else [])
    todo = [split for split in todo if not (folder / f"{split}.json").exists()]
    if not todo:
        return
    torch.cuda.reset_peak_memory_stats()
    base = load_base(root)
    model = base
    if name != "base":
        offset, epochs, prior = PLAN[name]
        rows = parts["train"]
        history = []
        for prev in prior:
            path = (
                folder.parent.parent / "A"
                if prev == "A" and strength == 0.5
                else folder.parent / prev
            )
            preds = align(rows, read(path / "train.jsonl"))
            history.append([p["pred"] != p["y"] for p in preds])
        rate, w = weights(len(rows), history, strength)
        save(
            folder / "weights.jsonl",
            [{"id": r["id"], "rate": a, "weight": b} for r, a, b in zip(rows, rate, w)],
        )
        if not (folder / "training.json").exists():
            seed = CFG["seed"] + offset
            model = fresh(base, seed, checkpointing=True)
            train(model, folder, rows, w, info, seed, epochs)
        else:
            model = PeftModel.from_pretrained(base, folder / "adapter")
    for split in todo:
        score(model, folder, parts[split], info, split)
        print(folder, split, (folder / f"{split}.json").read_text())


def run(key, seed=42, mode="train", micro=16):
    spec = SPECS[key]
    root = Path("runs/models") / key
    CFG.update(
        model=spec["model"],
        revision=spec["revision"],
        nf4=key == "q359",
        micro=micro,
        accum=16 // micro,
        eval_batch=8,
        seed=seed,
        gradient_checkpointing=True,
    )
    verify(root / "weights", spec)
    parts, info = prepare(root)
    if mode == "prepare":
        return
    assert torch.cuda.is_bf16_supported()
    probe(root, parts["train"], info)
    if mode == "probe":
        return
    dest = root / str(seed)
    dest.mkdir(exist_ok=True)
    save(dest / "settings.json", {"config": CFG, "E3": 0, "E4": 1, "E6": 0.5})
    if mode == "e2":
        member(root, dest / "long", "long", parts, info, 0)
        return
    if seed == 42:
        gc.collect()
        torch.cuda.empty_cache()
        member(root, dest / "base", "base", parts, info, 0)
    if mode == "base":
        return
    for strength, names in ((0, ["A", "B0", "C0"]), (1, ["B", "C"]), (0.5, ["B", "C"])):
        for name in names:
            gc.collect()
            torch.cuda.empty_cache()
            folder = dest / "E6" / name if strength == 0.5 else dest / name
            member(root, folder, name, parts, info, strength)


ROOT = Path("runs/models")
METHODS = {
    "E0": ["base"],
    "E1": ["A"],
    "E3": ["A", "B0", "C0"],
    "E4": ["A", "B", "C"],
    "E6": ["A", "E6/B", "E6/C"],
}


def audit(files, method, train, seed):
    y = np.array([r["y"] for r in train])
    strength = {"E4": 1, "E6": 0.5}.get(method, 0)
    errors = np.zeros(len(train))
    fit_s = rescore_s = peak = count = 0
    for i, folder in enumerate(files):
        if method == "E0":
            break
        fit = load(folder / "training.json")
        assert fit["seed"] == seed + i and fit["steps"] == 375 and fit["epochs"] == 1
        fit_s += fit["seconds"]
        peak = max(peak, fit["peak_MiB"])
        count = fit["trainable"]
        records = read(folder / "weights.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in train]
        rate = errors / max(i, 1)
        raw = 1 + strength * rate
        np.testing.assert_allclose([r["rate"] for r in records], rate)
        np.testing.assert_allclose([r["weight"] for r in records], raw / raw.mean())
        if strength and i < 2:
            errors += probabilities(train, folder, "train").argmax(1) != y
            rescore_s += load(folder / "train.json")["seconds"]
    return {
        "fit_s": fit_s,
        "rescore_s": rescore_s,
        "total_s": fit_s + rescore_s,
        "trainable": count,
        "peak_MiB": peak,
    }


def evaluate(key, seed):
    root = ROOT / key / str(seed)
    cfg = load(root / "settings.json")["config"]
    assert cfg["seed"] == seed and cfg["train"] == 6000 and cfg["rank"] == 8
    assert cfg["micro"] * cfg["accum"] == 16 and cfg["nf4"] == (key == "q359")
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    gold = np.array([r["y"] for r in dev])
    assert len(dev) == 1000 and len(train) == 6000
    metrics, pairs, right = [], [], {}
    for method, names in METHODS.items():
        if method == "E0" and seed != 42:
            continue
        files = [root / name for name in names]
        costs = audit(files, method, train, seed)
        p = np.stack([probabilities(dev, f, "dev") for f in files])
        pred = {"equal": p[0].argmax(1)} if len(names) == 1 else decisions(p)[1]
        for rule, choice in pred.items():
            ok = choice == gold
            right[method, rule] = ok
            metrics.append(
                {
                    "model": cfg["model"],
                    "seed": seed,
                    "method": method,
                    "rule": rule,
                    "correct": int(ok.sum()),
                    "wrong": int((~ok).sum()),
                    "accuracy_pct": int(ok.sum()) / 10,
                    "macro_f1": f1_score(gold, choice, average="macro"),
                    "all_wrong": int((p.argmax(2) != gold).all(0).sum()),
                    "ms": sum(load(f / "dev.json")["ms"] for f in files),
                    **costs,
                }
            )
            if method in ("E4", "E6"):
                pairs.append({"method": method, "rule": rule, **compare(right["E3", rule], ok)})
            print(key, seed, method, rule, int(ok.sum()))
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "paired.csv", pairs)
    return right


def compare_models(seed, models):
    data = [evaluate(key, seed) for key in models]
    if models == ["q35", "q359"]:
        folder = ROOT / "comparison" / "q35"
        folder.mkdir(exist_ok=True, parents=True)
        write_csv(
            folder / f"{seed}.csv",
            [{"method": m, "rule": r, **compare(data[0][m, r], data[1][m, r])} for m, r in data[0]],
        )


OUT = ROOT / "comparison/q35/repeat"
SEEDS = (42, 52, 62)
TRIPLES = ("E3", "E4", "E6")


def long_run(key, train, dev, gold):
    folder = ROOT / key / "42/long"
    fit = load(folder / "training.json")
    assert (fit["seed"], fit["steps"], fit["epochs"]) == (42, 1125, 3)
    assert fit["trainable"] == load(folder.parent / "A/training.json")["trainable"]
    weights = read(folder / "weights.jsonl")
    assert [w["id"] for w in weights] == [r["id"] for r in train]
    assert all(w["rate"] == 0 and w["weight"] == 1 for w in weights)
    pred = probabilities(dev, folder, "dev").argmax(1)
    ok = pred == gold
    row = {
        "model": key,
        "seed": 42,
        "method": "E2",
        "correct": int(ok.sum()),
        "wrong": int((~ok).sum()),
        "accuracy_pct": float(ok.sum() / 10),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "fit_s": fit["seconds"],
        "ms": load(folder / "dev.json")["ms"],
        "peak_MiB": fit["peak_MiB"],
    }
    return row, ok


def interval(delta):
    # Aynı sorunun üç tekrarı tek örnek sayılır.
    question = np.mean(delta, axis=0) * 100
    rng = np.random.default_rng(42)
    samples = rng.choice(question, size=(20000, len(question))).mean(1)
    return np.percentile(samples, [2.5, 97.5])


def summarize():
    OUT.mkdir(exist_ok=True, parents=True)
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    gold = np.array([r["y"] for r in dev])
    long_metrics, first, summary, paired = [], [], [], []
    for key in ("q35", "q359"):
        root = ROOT / key
        row, control = long_run(key, train, dev, gold)
        long_metrics.append(row)
        rights, records = {}, []
        ref = load(root / "42/settings.json")
        for seed in SEEDS:
            settings = load(root / str(seed) / "settings.json")
            settings["config"]["seed"] = 42
            assert settings == ref
            rights[seed] = evaluate(key, seed)
            with (root / str(seed) / "metrics.csv").open() as f:
                records.extend(csv.DictReader(f))
        for method in ("E1", *TRIPLES):
            first.append(
                {
                    "model": key,
                    "from": "E2",
                    "to": method,
                    **compare(control, rights[42][method, "equal"]),
                }
            )
        for rule in ("equal", "vote"):
            for method in TRIPLES:
                group = [r for r in records if r["method"] == method and r["rule"] == rule]
                assert [int(r["seed"]) for r in group] == list(SEEDS)
                scores = [float(r["accuracy_pct"]) for r in group]
                summary.append(
                    {
                        "model": key,
                        "rule": rule,
                        "method": method,
                        **{f"n{s}": int(r["correct"]) for s, r in zip(SEEDS, group)},
                        "mean_pct": mean(scores),
                        "sd_pp": stdev(scores),
                        **{
                            k: mean(float(r[k]) for r in group)
                            for k in ("macro_f1", "all_wrong", "total_s", "ms")
                        },
                    }
                )
                if method == "E3":
                    continue
                delta = [
                    rights[s][method, rule].astype(int) - rights[s]["E3", rule].astype(int)
                    for s in SEEDS
                ]
                lo, hi = interval(delta)
                paired.append(
                    {
                        "model": key,
                        "rule": rule,
                        "method": method,
                        "reference": "E3",
                        **{f"net{s}": int(d.sum()) for s, d in zip(SEEDS, delta)},
                        "mean_pp": 100 * np.mean(delta),
                        "low": lo,
                        "high": hi,
                    }
                )
    for name, rows in (
        ("e2", long_metrics),
        ("vs_e2", first),
        ("summary", summary),
        ("paired", paired),
    ):
        write_csv(OUT / f"{name}.csv", rows)


TEST = OUT.parent / "test"
TEST_METHODS = {**METHODS, "E2": ["long"]}


def test_members():
    for seed in SEEDS:
        for method, names in TEST_METHODS.items():
            if seed == 42 or method not in ("E0", "E2"):
                yield seed, method, names


def freeze_test():
    """Aynı soru ve adaptörlerle devam edildiğini puanlamadan önce doğrula."""
    files = [Path("data/final.jsonl"), Path("configs/q35.json")]
    rows = read(files[0])
    assert len(rows) == 1221
    for key, spec in SPECS.items():
        root = ROOT / key
        verify(root / "weights", spec)
        files.extend(
            [
                root / "data/stats.json",
                root / "weights/tokenizer.json",
                root / "weights/chat_template.jinja",
                root / "weights/config.json",
            ]
        )
        all_rows = rows.copy()
        for split, n in (("train", 6000), ("dev", 1000)):
            path = root / "data" / f"{split}.jsonl"
            files.append(path)
            other = read(path)
            assert len(other) == n
            all_rows.extend(other)
        assert len({r["id"] for r in all_rows}) == len(all_rows)
        assert len({question_key(r) for r in all_rows}) == len(all_rows)
        for seed in SEEDS:
            path = root / str(seed) / "settings.json"
            files.append(path)
            cfg = load(path)["config"]
            assert cfg["seed"] == seed and cfg["revision"] == spec["revision"]
            assert cfg["eval_batch"] == 8 and cfg["nf4"] == (key == "q359")
        for seed, method, names in test_members():
            if method == "E0":
                continue
            for name in names:
                folder = root / str(seed) / name / "adapter"
                files.extend([folder / "adapter_model.safetensors", folder / "adapter_config.json"])
    TEST.mkdir(parents=True, exist_ok=True)
    save(
        TEST / "protocol.json",
        {
            "methods": TEST_METHODS,
            "seeds": SEEDS,
            "rule": "equal",
            "n": len(rows),
            "sha256": {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))
            },
        },
    )
    return rows


def test_model(key, rows):
    root = ROOT / key
    info = load(root / "data/stats.json")
    assert not info["enable_thinking"]
    tok = AutoTokenizer.from_pretrained(root / "weights", local_files_only=True)
    for row in rows:
        row["tokens"] = encode(tok, row, info["candidates"], enable_thinking=False)
    base = None
    for seed, _, names in test_members():
        for name in names:
            folder = root / str(seed) / name
            if (folder / "test.json").exists():
                probabilities(rows, folder, "test")
                continue
            if base is None:
                CFG.update(load(root / "42/settings.json")["config"])
                base = load_base(root)
                validate(base, rows[0], info)
            print("Test", folder, flush=True)
            if name == "base":
                score(base, folder, rows, info, "test")
            else:
                model = PeftModel.from_pretrained(base, folder / "adapter")
                score(model, folder, rows, info, "test")
                base = model.unload()
                del model


def final():
    rows = freeze_test()
    for key in SPECS:
        gc.collect()
        torch.cuda.empty_cache()
        test_model(key, rows)
    test_report()


def test_report():
    rows = read("data/final.jsonl")
    gold = np.array([r["y"] for r in rows])
    assert len(rows) == 1221
    summary, pairs = [], []
    for key in SPECS:
        scores = {m: [] for m in TEST_METHODS}
        for seed, method, names in test_members():
            folder = ROOT / key / str(seed)
            vectors = [probabilities(rows, folder / name, "test") for name in names]
            pred = np.mean(vectors, axis=0).argmax(1)
            scores[method].append((pred == gold).astype(int))
        for method in sorted(scores):
            correct = np.array(scores[method]).sum(axis=1)
            pct = 100 * correct / len(rows)
            summary.append(
                dict(
                    model=key,
                    method=method,
                    n=len(rows),
                    n42=correct[0],
                    n52=correct[1] if len(pct) > 1 else "",
                    n62=correct[2] if len(pct) > 1 else "",
                    mean_pct=mean(pct),
                    sd_pp=stdev(pct) if len(pct) > 1 else "",
                )
            )
        for method in ("E4", "E6"):
            delta = np.subtract(scores[method], scores["E3"])
            lo, hi = interval(delta)
            pairs.append(
                dict(
                    model=key,
                    method=method,
                    reference="E3",
                    mean_pp=delta.mean() * 100,
                    low_pp=lo,
                    high_pp=hi,
                )
            )
    write_csv(TEST / "summary.csv", summary)
    write_csv(TEST / "paired.csv", pairs)
