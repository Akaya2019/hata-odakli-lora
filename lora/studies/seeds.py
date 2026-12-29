"""E10 tohum tekrarları ve soru bazında tutarlılık."""

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score

from lora.common import CFG, align, read, save
from lora.evaluation import compare, ensemble, load, probabilities, write_csv
from lora.training import train_group

ROOT = Path("runs/E10")
SEEDS = (42, 52, 62)
METHODS = {"E3": 0, "E4": 1, "E6": 0.5}


def locations(seed, output=None):
    base = Path("runs/lambda1") if seed == 42 else ROOT / str(seed)
    alt = Path("runs/E6") if seed == 42 else base / "E6"
    if output is not None:
        base = output / str(seed)
        alt = base / "E6"
    return {
        "E3": (base / "A", base / "B0", base / "C0"),
        "E4": (base / "A", base / "B", base / "C"),
        "E6": (base / "A", alt / "B", alt / "C"),
    }


def check_training(seed, method, folders, train, rank=8, *, expanded=False):
    strength = METHODS[method]
    reference = load(Path("runs/lambda1/settings.json"))
    reference["config"]["seed"] = seed
    reference["config"]["rank"] = rank
    if expanded:
        # E12’de λ ortak ayardır. E3 geçmiş hataları kullanmadığı için λ sonucu etkilemez.
        reference["config"].update({"train": 8000, "lambda": 0.5})
    elif method == "E6":
        reference["config"]["lambda"] = strength
        if seed == 42 and rank == 8:
            reference["config"]["method"] = "E6"
    assert len(train) == reference["config"]["train"]
    assert load(folders[1].parent / "settings.json") == reference
    y = np.array([r["y"] for r in train])
    errors = np.zeros(len(train))
    for i, folder in enumerate(folders):
        fit = load(folder / "training.json")
        assert fit["seed"] == seed + i and fit["epochs"] == 1 and fit["steps"] == len(train) // 16
        records = read(folder / "weights.jsonl")
        by_id = {r["id"]: r for r in records}
        assert len(by_id) == len(records) == len(train)
        stored = [by_id[r["id"]] for r in train]
        rate = errors / max(i, 1)
        raw = 1 + strength * rate
        np.testing.assert_allclose([r["rate"] for r in stored], rate, atol=1e-10)
        np.testing.assert_allclose([r["weight"] for r in stored], raw / raw.mean(), atol=1e-10)
        if strength and i < 2:
            errors += probabilities(train, folder, "train").argmax(1) != y


def summarize(values):
    return {
        "mean": round(mean(values), 6),
        "sample_sd": round(stdev(values), 6),
        "min": min(values),
        "max": max(values),
    }


def group(seed, train, dev):
    gold = np.array([r["y"] for r in dev])
    dest = ROOT / str(seed) / "comparison"
    dest.mkdir(parents=True, exist_ok=True)
    results, right = [], {}
    for method, folders in locations(seed).items():
        check_training(seed, method, folders, train)
        vectors = np.stack([probabilities(dev, folder, "dev") for folder in folders])
        p = ensemble(vectors)
        pred = p.argmax(1)
        ok = pred == gold
        right[method] = ok
        if seed == 42:
            path = (
                Path("runs/E6/dev_ensemble.jsonl")
                if method == "E6"
                else Path("runs/lambda1/dev") / f"{method}.jsonl"
            )
            archived = align(dev, read(path))
            np.testing.assert_allclose(p, [r["p"] for r in archived])
        save(
            dest / f"{method}.jsonl",
            [
                {
                    "id": r["id"],
                    "choices": r["choices"],
                    "y": r["y"],
                    "p": v.tolist(),
                    "pred": int(t),
                }
                for r, v, t in zip(dev, p, pred)
            ],
        )
        fit = [load(f / "training.json") for f in folders]
        rescore = (
            sum(load(f / "train.json")["seconds"] for f in folders[:2]) if method != "E3" else 0
        )
        member_ok = vectors.argmax(2) == gold
        results.append(
            {
                "seed": seed,
                "method": method,
                "correct": int(ok.sum()),
                "wrong": int((~ok).sum()),
                "accuracy_pct": int(ok.sum()) * 100 / len(dev),
                "macro_f1": float(f1_score(gold, pred, average="macro")),
                "A": int(member_ok[0].sum()),
                "B": int(member_ok[1].sum()),
                "C": int(member_ok[2].sum()),
                "AB": int(sum(vectors[:2].mean(0).argmax(1) == gold)),
                "all_wrong": int((~member_ok.any(0)).sum()),
                "fit_s": sum(f["seconds"] for f in fit),
                "rescore_s": rescore,
                "peak_MiB": max(f["peak_MiB"] for f in fit),
                "ms_per_question": sum(load(f / "dev.json")["ms"] for f in folders),
            }
        )
    pairs = [
        {"seed": seed, "contrast": f"{b}-{a}", **compare(right[a], right[b])}
        for a, b in (("E3", "E4"), ("E3", "E6"), ("E4", "E6"))
    ]
    write_csv(dest / "metrics.csv", results)
    write_csv(dest / "pairs.csv", pairs)
    print(seed, [(r["method"], r["correct"]) for r in results])
    return results, pairs


def report(seeds=SEEDS):
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    assert len({r["id"] for r in train}) == len(train) == 6000
    assert len({r["id"] for r in dev}) == len(dev) == 1000
    assert len({r["id"] for r in train + dev}) == 7000
    scores, pairs = [], []
    for seed in seeds:
        r, d = group(seed, train, dev)
        scores.extend(r)
        pairs.extend(d)
    if seeds != SEEDS:
        return
    summaries = [
        {"method": m, **summarize([r["accuracy_pct"] for r in scores if r["method"] == m])}
        for m in METHODS
    ]
    diffs = []
    for contrast in ("E4-E3", "E6-E3", "E6-E4"):
        values = [r["pp"] for r in pairs if r["contrast"] == contrast]
        diffs.append(
            {
                "contrast": contrast,
                **summarize(values),
                "wins": sum(v > 0 for v in values),
                "ties": values.count(0),
                "losses": sum(v < 0 for v in values),
            }
        )
    for name, rows in (
        ("metrics", scores),
        ("pairs", pairs),
        ("summary", summaries),
        ("differences", diffs),
    ):
        write_csv(ROOT / f"{name}.csv", rows)
    print(summaries, diffs)


def consistency(method, seeds):
    rows = read("data/dev.jsonl")
    gold = np.array([r["y"] for r in rows])
    predictions = []
    for seed in seeds:
        folders = locations(seed)[method]
        p = ensemble([probabilities(rows, f, "dev") for f in folders])
        predictions.append(p.argmax(1))
    pred = np.array(predictions)
    ok = pred == gold
    return {
        "method": method,
        "always_right": int(ok.all(0).sum()),
        "always_wrong": int((~ok).all(0).sum()),
        "sometimes_right": int((ok.any(0) & ~ok.all(0)).sum()),
        "different_letters": int((pred != pred[0]).any(0).sum()),
    }


def repeat():
    reference = json.loads(Path("runs/lambda1/settings.json").read_text())
    if CFG != reference["config"] or reference["smoke"]:
        raise ValueError("Ortak ayarlar 42–44 referansıyla eşleşmeli")
    for start in (52, 62):
        train_group(start)


def check():
    write_csv(ROOT / "consistency.csv", [consistency(m, SEEDS) for m in METHODS])
