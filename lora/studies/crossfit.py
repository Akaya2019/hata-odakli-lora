"""E9 iç içe çapraz tahmin, veri ayrımı ve maliyet denetimleri."""

from pathlib import Path
from statistics import mean

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM

from lora.common import CFG, align, read, save
from lora.evaluation import compare, ensemble, load, probabilities, write_csv
from lora.studies.seeds import SEEDS, locations, summarize
from lora.training import fresh, score, train, weights

ROOT = Path("runs/E9")
FOLDS = (0, 1, 2)


def split_folds(rows):
    labels = [r["y"] for r in rows]
    splitter = StratifiedKFold(3, shuffle=True, random_state=CFG["split_seed"])
    folds = np.empty(len(rows), dtype=int)
    for k, (_, held) in enumerate(splitter.split(rows, labels)):
        folds[held] = k
    return folds


def select(rows, folds, mask):
    return [r for r, k in zip(rows, folds) if k in mask]


def errors(rows, predictions):
    return [r["pred"] != r["y"] for r in align(rows, predictions)]


def base_model():
    return AutoModelForCausalLM.from_pretrained(
        "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")


def fit_score(folder, rows, history, seed, targets, info):
    folder.mkdir(exist_ok=True, parents=True)
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) >= 2000
    assert all(ids.isdisjoint(r["id"] for r in part) for part in targets.values())
    rate, w = weights(len(rows), history, CFG["lambda"])
    save(
        folder / "weights.jsonl",
        [{"id": r["id"], "rate": a, "weight": v} for r, a, v in zip(rows, rate, w)],
    )
    if not (folder / "training.json").exists():
        torch.cuda.reset_peak_memory_stats()
        train(fresh(base_model(), seed), folder, rows, w, info, seed, 1)
    missing = [k for k in targets if not (folder / f"{k}.json").exists()]
    if missing:
        model = PeftModel.from_pretrained(base_model(), folder / "adapter")
        for k in missing:
            score(model, folder, targets[k], info, k)


def inner_predictions(root, held):
    # Dış kat hariç iki parça birbirini puanlar. Her parça yalnız kendisiyle eğitilir.
    other = [k for k in FOLDS if k != held]
    i, j = other
    return read(root / f"inner_{i}" / f"fold_{j}.jsonl") + read(
        root / f"inner_{j}" / f"fold_{i}.jsonl"
    )


def run_seed(seed, rows, dev, folds, info):
    root = ROOT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    shared = locations(seed)["E4"][0]
    reference = load(shared.parent / "settings.json")
    assert reference["config"] == {**CFG, "seed": seed} and not reference["smoke"]
    save(
        root / "settings.json",
        {
            **reference,
            "shared_A": str(shared),
            "fold_seed": CFG["split_seed"],
            "outer_folds": 3,
            "inner_folds": 2,
        },
    )
    partitions = [select(rows, folds, [i]) for i in FOLDS]
    for member in ("A", "B"):
        if member == "B":
            # Üç iç A modeli, altı yönlü iç tahmin için tekrar kullanılır.
            for i in FOLDS:
                targets = {f"fold_{j}": partitions[j] for j in FOLDS if j != i}
                fit_score(root / f"inner_{i}", partitions[i], [], seed, targets, info)
        oof = []
        for k in FOLDS:
            subset = select(rows, folds, set(FOLDS) - {k})
            history = [] if member == "A" else [errors(subset, inner_predictions(root, k))]
            folder = root / f"{member}_{k}"
            fit_score(
                folder, subset, history, seed + int(member == "B"), {"held": partitions[k]}, info
            )
            oof.extend(align(partitions[k], read(folder / "held.jsonl")))
        save(root / f"{member}_oof.jsonl", align(rows, oof))
        full_history = [errors(rows, read(root / "A_oof.jsonl"))]
        if member == "B":
            full_history.append(errors(rows, oof))
        target = "B" if member == "A" else "C"
        fit_score(root / target, rows, full_history, seed + len(full_history), {"dev": dev}, info)


def validate_fit(folder, rows, seed, history=()):
    records = read(folder / "weights.jsonl")
    assert [r["id"] for r in records] == [r["id"] for r in rows]
    rate = np.mean(history, axis=0) if history else np.zeros(len(rows))
    raw = 1 + rate
    np.testing.assert_allclose([r["rate"] for r in records], rate)
    np.testing.assert_allclose([r["weight"] for r in records], raw / raw.mean())
    fit = load(folder / "training.json")
    assert fit["seed"] == seed and fit["epochs"] == 1 and fit["steps"] == len(rows) // 16


def mistakes(rows, predictions):
    return np.array([r["pred"] != r["y"] for r in align(rows, predictions)])


def partitions(rows):
    assignment = read(ROOT / "folds.jsonl")
    assert len(rows) == len(assignment) == 6000
    assert [r["id"] for r in rows] == [r["id"] for r in assignment]
    fold = {r["id"]: r["fold"] for r in assignment}
    assert len(fold) == 6000
    parts = [[r for r in rows if fold[r["id"]] == k] for k in range(3)]
    assert [len(p) for p in parts] == [2000] * 3
    assert set(fold).isdisjoint(r["id"] for r in read("data/dev.jsonl"))
    return fold, parts


def audit(seed):
    root = ROOT / str(seed)
    rows = read("data/train.jsonl")
    fold, parts = partitions(rows)
    shared, standard_b, _ = locations(seed)["E4"]
    settings = load(root / "settings.json")
    assert settings["config"] == load(shared.parent / "settings.json")["config"]
    assert settings["config"]["lambda"] == 1 and settings["shared_A"] == str(shared)
    validate_fit(shared, rows, seed)
    for i, part in enumerate(parts):
        validate_fit(root / f"inner_{i}", part, seed)
    assembled = {"A": [], "B": []}
    for k, held in enumerate(parts):
        subset = [r for r in rows if fold[r["id"]] != k]
        inner = []
        for i in range(3):
            if i == k:
                continue
            j = 3 - i - k
            probabilities(parts[j], root / f"inner_{i}", f"fold_{j}")
            inner.extend(read(root / f"inner_{i}" / f"fold_{j}.jsonl"))
        for member, collected in assembled.items():
            folder = root / f"{member}_{k}"
            history = [] if member == "A" else [mistakes(subset, inner)]
            validate_fit(folder, subset, seed + (member == "B"), history)
            probabilities(held, folder, "held")
            collected.extend(read(folder / "held.jsonl"))
    history = []
    result = {}
    for member, in_sample in (("A", shared), ("B", standard_b)):
        records = read(root / f"{member}_oof.jsonl")
        assert records == align(rows, assembled[member])
        wrong = mistakes(rows, records)
        history.append(wrong)
        standard = mistakes(rows, read(in_sample / "train.jsonl"))
        result[member] = {
            "oof_errors": int(wrong.sum()),
            "E4_training_errors": int(standard.sum()),
            "only_oof_wrong": int(sum(wrong & ~standard)),
            "only_E4_wrong": int(sum(~wrong & standard)),
        }
        target = "B" if member == "A" else "C"
        validate_fit(root / target, rows, seed + len(history), history)
    result["both_oof_wrong"] = int(sum(history[0] & history[1]))
    save(root / "audit.json", result)
    return result


def costs(folders, method, root):
    main = [load(folder / "training.json") for folder in folders]
    extra = []
    rescoring = []
    if method == "E9":
        for i in range(3):
            inner = root / f"inner_{i}"
            extra.append(load(inner / "training.json"))
            rescoring.extend(load(inner / f"fold_{j}.json") for j in range(3) if i != j)
            for name in ("A", "B"):
                aux = root / f"{name}_{i}"
                extra.append(load(aux / "training.json"))
                rescoring.append(load(aux / "held.json"))
    elif method != "E3":
        rescoring = [load(f / "train.json") for f in folders[:2]]
    fit = sum(f["seconds"] for f in main)
    auxiliary = sum(f["seconds"] for f in extra)
    score = sum(f["seconds"] for f in rescoring)
    return {
        "steps": sum(f["steps"] for f in main + extra),
        "fit_s": fit,
        "aux_fit_s": auxiliary,
        "rescore_s": score,
        "total_s": fit + auxiliary + score,
        "peak_MiB": max(f["peak_MiB"] for f in main + extra),
        "ms_per_question": sum(load(f / "dev.json")["ms"] for f in folders),
    }


def evaluate(seed):
    print("Audit", seed, audit(seed))
    root = ROOT / str(seed)
    dev = read("data/dev.jsonl")
    y = np.array([r["y"] for r in dev])
    paths = locations(seed)
    paths["E9"] = (paths["E4"][0], root / "B", root / "C")
    metrics = []
    correct = {}
    for name, folders in paths.items():
        vectors = np.stack([probabilities(dev, f, "dev") for f in folders])
        p = ensemble(vectors)
        if name != "E9":
            archived = probabilities(dev, ROOT.parent / "E10" / str(seed) / "comparison", name)
            np.testing.assert_allclose(p, archived)
        else:
            save(
                root / "dev_ensemble.jsonl",
                [
                    {
                        "id": r["id"],
                        "choices": r["choices"],
                        "y": r["y"],
                        "pred": int(v.argmax()),
                        "p": v.tolist(),
                    }
                    for r, v in zip(dev, p)
                ],
            )
        pred = p.argmax(1)
        ok = pred == y
        correct[name] = ok
        member_ok = vectors.argmax(2) == y
        metrics.append(
            {
                "seed": seed,
                "method": name,
                "correct": int(sum(ok)),
                "wrong": int(sum(~ok)),
                "accuracy_pct": int(sum(ok)) / 10,
                "macro_f1": float(f1_score(y, pred, average="macro")),
                "A": int(sum(member_ok[0])),
                "B": int(sum(member_ok[1])),
                "C": int(sum(member_ok[2])),
                "AB": int(sum(vectors[:2].mean(0).argmax(1) == y)),
                "all_wrong": int(sum(~member_ok.any(0))),
                **costs(folders, name, root),
            }
        )
    pairs = [
        {"seed": seed, "contrast": f"E9-{name}", **compare(correct[name], correct["E9"])}
        for name in ("E3", "E4", "E6")
    ]
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "pairs.csv", pairs)
    print(seed, [(r["method"], r["correct"]) for r in metrics])
    return metrics, pairs


def report(seeds):
    metrics, pairs = [], []
    for seed in seeds:
        per_seed, contrasts = evaluate(seed)
        metrics.extend(per_seed)
        pairs.extend(contrasts)
    if seeds != SEEDS:
        return
    summary = []
    for name in ("E3", "E4", "E6", "E9"):
        group = [r for r in metrics if r["method"] == name]
        summary.append(
            {
                "method": name,
                **summarize([r["accuracy_pct"] for r in group]),
                **{
                    k: mean(r[k] for r in group)
                    for k in (
                        "macro_f1",
                        "all_wrong",
                        "fit_s",
                        "aux_fit_s",
                        "rescore_s",
                        "total_s",
                        "ms_per_question",
                    )
                },
            }
        )
    differences = []
    for name in ("E9-E3", "E9-E4", "E9-E6"):
        delta = [r["pp"] for r in pairs if r["contrast"] == name]
        differences.append(
            {
                "contrast": name,
                **summarize(delta),
                "wins": sum(v > 0 for v in delta),
                "ties": delta.count(0),
                "losses": sum(v < 0 for v in delta),
            }
        )
    for name, values in (
        ("metrics", metrics),
        ("pairs", pairs),
        ("summary", summary),
        ("differences", differences),
    ):
        write_csv(ROOT / f"{name}.csv", values)


def run():
    assert torch.cuda.is_bf16_supported() and CFG["lambda"] == 1
    info = load(Path("data/stats.json"))
    assert all(CFG[k] == v for k, v in info["config"].items())
    rows, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    assert len(rows) == 6000 and len(dev) == 1000 and len({r["id"] for r in rows + dev}) == 7000
    folds = split_folds(rows)
    ROOT.mkdir(exist_ok=True)
    save(ROOT / "folds.jsonl", [{"id": r["id"], "fold": int(k)} for r, k in zip(rows, folds)])
    for seed in SEEDS:
        run_seed(seed, rows, dev, folds, info)
