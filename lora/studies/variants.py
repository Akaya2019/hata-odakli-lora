"""E6–E8 için hata tanımları ve geliştirme karşılaştırması."""

import json
from itertools import combinations
from pathlib import Path
from shutil import copytree

import numpy as np
from sklearn.metrics import f1_score

from lora.common import CFG, align, read, save
from lora.evaluation import compare, ensemble, load, probabilities, write_csv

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
    from lora.training import weights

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

    from lora.training import fresh, train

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
    from lora.training import run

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


def verify_weights(method, root):
    """Saklanan katsayıları eğitim tahminlerinden vektörel olarak yeniden hesapla."""
    rows = read("data/train.jsonl")
    y = np.array([r["y"] for r in rows])
    history = []
    stats = {}
    for member, prior in (("B", SOURCE / "A"), ("C", root / "B")):
        p = probabilities(rows, prior, "train")
        gold = p[np.arange(len(y)), y]
        wrong = p.argmax(1) != y
        if method == "E7":
            score = wrong * np.where((p > gold[:, None]).sum(1) == 1, 1.0, 0.25)
        elif method == "E8":
            score = wrong * (1 - p.max(1) + gold)
        else:
            score = wrong.astype(float)
        history.append(score)
        rate = np.mean(history, axis=0)
        raw = 1 + STRENGTH.get(method, 1) * rate
        stored = read(root / member / "weights.jsonl")
        values = {r["id"]: r for r in stored}
        assert len(values) == len(stored) == len(rows)
        w = np.array([values[r["id"]]["weight"] for r in rows])
        np.testing.assert_allclose([values[r["id"]]["rate"] for r in rows], rate, atol=1e-10)
        np.testing.assert_allclose(w, raw / raw.mean(), atol=1e-10)
        stats[member] = {
            "min": float(w.min()),
            "max": float(w.max()),
            "mean": float(w.mean()),
            "std": float(w.std()),
            "A_wrong_share": float(w[history[0] > 0].sum() / w.sum()),
        }
    return stats


def evaluate(methods):
    out = Path("runs/dev_comparison")
    out.mkdir(exist_ok=True)
    rows = read("data/dev.jsonl")
    y = np.array([r["y"] for r in rows])
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    summary, decisions, stats = [], {}, {}
    for method in ["E3", "E4", *methods]:
        root = Path("runs") / method if method in STRENGTH else SOURCE
        settings = load(root / "settings.json")
        expected = load(SOURCE / "settings.json")
        if method in STRENGTH:
            expected["config"].update({"method": method, "lambda": STRENGTH[method]})
        assert settings == expected
        if method != "E3":
            stats[method] = verify_weights(method, root)
        folders = (
            [SOURCE / "A", SOURCE / "B0", SOURCE / "C0"]
            if method == "E3"
            else [SOURCE / "A", root / "B", root / "C"]
        )
        fits = [load(folder / "training.json") for folder in folders]
        assert [f["seed"] for f in fits] == [42, 43, 44]
        assert all(f["steps"] == 375 and f["epochs"] == 1 for f in fits)
        vectors = np.stack([probabilities(rows, f, "dev") for f in folders])
        p = ensemble(vectors)
        pred = p.argmax(1)
        right = pred == y
        decisions[method] = right
        if method in STRENGTH:
            save(
                root / "dev_ensemble.jsonl",
                [
                    {
                        "id": r["id"],
                        "choices": r["choices"],
                        "y": r["y"],
                        "p": v.tolist(),
                        "pred": int(v.argmax()),
                    }
                    for r, v in zip(rows, p)
                ],
            )
        else:
            np.testing.assert_allclose(p, probabilities(rows, SOURCE / "dev", method))
        members = vectors.argmax(2) == y
        extra = 0 if method == "E3" else sum(load(f / "train.json")["seconds"] for f in folders[:2])
        summary.append(
            {
                "method": method,
                "correct": int(right.sum()),
                "wrong": int((~right).sum()),
                "accuracy": right.mean(),
                "macro_f1": f1_score(y, pred, average="macro"),
                "nll": -np.log(p[np.arange(len(y)), y].clip(1e-30)).mean(),
                "A": int(members[0].sum()),
                "B": int(members[1].sum()),
                "C": int(members[2].sum()),
                "AB": int((vectors[:2].mean(0).argmax(1) == y).sum()),
                "all_wrong": int((~members.any(0)).sum()),
                "rescued_vs_A": int((right & ~members[0]).sum()),
                "lost_vs_A": int((~right & members[0]).sum()),
                "fit_s": sum(f["seconds"] for f in fits),
                "rescore_s": extra,
                "total_s": sum(f["seconds"] for f in fits) + extra,
                "peak_MiB": max(f["peak_MiB"] for f in fits),
                "ms_per_question": sum(load(f / "dev.json")["ms"] for f in folders),
            }
        )
    pairs = {f"{a}_{b}": compare(decisions[a], decisions[b]) for a, b in combinations(decisions, 2)}
    for r in summary:
        print(r["method"], r["correct"], r["macro_f1"], r["B"], r["C"], r["all_wrong"])
    for k, v in pairs.items():
        print(k, v["fixed"], v["lost"], v["net"], round(v["mcnemar"], 4))
    if set(methods) == set(STRENGTH):
        write_csv(out / "metrics.csv", summary)
        save(out / "pairs.json", pairs)
        save(out / "weights.json", stats)
        write_csv(
            out / "decisions.csv",
            [
                {"id": r["id"], **{k: int(v[i]) for k, v in decisions.items()}}
                for i, r in enumerate(rows)
            ],
        )


def grouped_scores(split):
    rows = read(f"data/{split}.jsonl")
    y = np.array([r["y"] for r in rows])
    a = probabilities(rows, SOURCE / "A", split)
    wrong = a.argmax(1) != y
    higher = (a > a[np.arange(len(y)), y, None]).sum(1)
    groups = {
        "A_correct": ~wrong,
        "A_wrong_tied": wrong & (higher == 0),
        "A_wrong_one_higher": wrong & (higher == 1),
        "A_wrong_two_or_more_higher": wrong & (higher >= 2),
    }
    assert np.all(np.sum(list(groups.values()), axis=0) == 1)
    folders = {
        "E3": (Path("runs/diagnosis") if split == "train" else SOURCE) / "B0",
        "E4": SOURCE / "B",
    }
    folders.update({name: Path("runs") / name / "B" for name in STRENGTH})
    correct = {
        k: probabilities(rows, folder, split).argmax(1) == y for k, folder in folders.items()
    }
    return [
        {
            "split": split,
            "group": label,
            "size": int(mask.sum()),
            **{k: int(sum(v & mask)) for k, v in correct.items()},
        }
        for label, mask in groups.items()
    ]


def reuse(source, target):
    src, dst = Path("runs") / source, Path("runs") / target
    settings = json.loads((src / "settings.json").read_text())
    old = settings["config"]
    if settings["smoke"] or {**old, "lambda": CFG["lambda"]} != CFG:
        raise ValueError("Yalnız lambda değiştirilebilir")
    if (src / "frozen.json").exists():
        raise ValueError("Son değerlendirme öncesinde varyant seçilmeli")
    dst.mkdir()
    settings["config"] = CFG
    save(dst / "settings.json", settings)
    save(dst / "shared.json", {"source": source, "strength": old["lambda"]})
    for name in ("base", "A", "B0", "C0", "long"):
        if (src / name / "dev.json").exists():
            copytree(src / name, dst / name)
